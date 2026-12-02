"""
AI Agronomic Advisor & Multi-Turn Chatbot powered by Google Gemini API (google-genai SDK).
Reads GEMINI_API_KEY securely from environment/.env via python-dotenv.
IMPORTANT: Never classifies images or overrides the TensorFlow CNN prediction.
Supports both AI Studio keys and standard Gemini API keys with automatic multi-model failover
and a PlantVillage agronomic fallback when upstream API endpoints are temporarily unavailable.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from config import BASE_DIR, get_gemini_model


CHATBOT_ROLES: Dict[str, Dict[str, str]] = {
    "Plant Pathologist (Diagnosis & Biology)": {
        "model": "gemini-4-hydrogen",
        "fallback_model": "gemini-3.1-flash-lite",
        "thinking_level": "LOW",
        "system_instruction": (
            "You are a senior agricultural plant pathologist. Help growers understand crop diseases, "
            "causal pathogens (fungi, bacteria, oomycetes, viruses, mites), symptom progression, "
            "and accurate scouting practices. Ground advice in integrated pest management (IPM) and never "
            "claim to classify raw images yourself—respect any provided TensorFlow CNN scan metrics."
        ),
    },
    "Organic & IPM Crop Advisor": {
        "model": "gemini-4-hydrogen",
        "fallback_model": "gemini-3.1-flash-lite",
        "thinking_level": "LOW",
        "system_instruction": (
            "You are an Organic & Integrated Pest Management (IPM) specialist. Provide practical, "
            "eco-friendly crop protection guidance covering biological controls, cultural sanitation, "
            "resistant cultivars, drip irrigation scheduling, and OMRI-compatible treatments."
        ),
    },
    "Quick Field Triage Assistant": {
        "model": "gemini-3.1-flash-lite",
        "fallback_model": "gemini-4-hydrogen",
        "thinking_level": "LOW",
        "system_instruction": (
            "You are a fast field triage assistant for farmers. Respond concisely using short, "
            "actionable bullet points covering immediate containment, isolation, and safe next steps."
        ),
    },
    "Deep Outbreak & Prevention Strategist": {
        "model": "gemini-4-hydrogen",
        "fallback_model": "gemini-3.1-flash-lite",
        "thinking_level": "MEDIUM",
        "system_instruction": (
            "You are an agricultural epidemiologist and prevention strategist. Analyze multi-factor "
            "outbreak risks, crop rotation cycles, microclimate humidity drivers, and long-term field "
            "resistance management plans in thorough scientific detail."
        ),
    },
}

_ENV_PATH = BASE_DIR / ".env"
_CLIENT_CACHE: Dict[str, Any] = {}
_DISCOVERED_MODELS_CACHE: Dict[str, List[str]] = {}
_MODEL_COOLDOWN_UNTIL: Dict[str, float] = {}
_COOLDOWN_TRANSIENT_SECONDS = 60.0
_COOLDOWN_NOT_FOUND_SECONDS = 600.0


def _get_api_key() -> str:
    """Retrieve GEMINI_API_KEY from environment, loading .env once only when needed."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key and _ENV_PATH.exists():
        load_dotenv(dotenv_path=_ENV_PATH, override=False)
        key = os.getenv("GEMINI_API_KEY", "").strip()
    if key in ("", "MY_GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE"):
        return ""
    return key


def _get_genai_client(api_key: str):
    """Return a cached google-genai Client configured for fast failover (no 20s tenacity stalls)."""
    client = _CLIENT_CACHE.get(api_key)
    if client is None:
        from google import genai
        from google.genai import types

        http_opts = types.HttpOptions(
            timeout=12000,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        client = genai.Client(api_key=api_key, http_options=http_opts)
        _CLIENT_CACHE[api_key] = client
    return client


def is_ai_configured() -> bool:
    """Return True if a non-placeholder GEMINI_API_KEY is available in the environment."""
    return bool(_get_api_key())


def _friendly_api_error(exc: Exception, model_name: str) -> str:
    err_str = str(exc)
    if "403" in err_str or "PERMISSION_DENIED" in err_str or "API_KEY_INVALID" in err_str:
        return "Gemini API key was rejected or lacks permission. Please verify `GEMINI_API_KEY` in `.env`."
    if "503" in err_str or "UNAVAILABLE" in err_str:
        return (
            f"Gemini model `{model_name}` is temporarily busy (503 high demand). "
            "Please try sending your message again in a few seconds."
        )
    if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
        return (
            f"Gemini API quota or rate limit reached for `{model_name}` (429). "
            "Please wait a moment and try again."
        )
    if "404" in err_str or "NOT_FOUND" in err_str:
        return f"Configured Gemini model `{model_name}` is unavailable (404)."
    return f"AI service temporarily unavailable ({type(exc).__name__})."


def _build_generate_config(
    types_mod: Any,
    *,
    system_instruction: str,
    model_name: str,
    thinking_level: str = "LOW",
) -> Any:
    kwargs: Dict[str, Any] = {"system_instruction": system_instruction}
    if model_name == "gemini-4-hydrogen":
        lvl = getattr(types_mod.ThinkingLevel, thinking_level.upper(), types_mod.ThinkingLevel.LOW)
        kwargs["thinking_config"] = types_mod.ThinkingConfig(thinking_level=lvl)
    return types_mod.GenerateContentConfig(**kwargs)


def _discover_available_gemini_models(client: Any, api_key: str) -> List[str]:
    """Discover available generateContent-capable Gemini text models for this key as a last resort."""
    cached = _DISCOVERED_MODELS_CACHE.get(api_key)
    if cached is not None:
        return cached
    found: List[str] = []
    try:
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").removeprefix("models/")
            methods = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            if not name.startswith("gemini-"):
                continue
            if any(bad in name for bad in ("embedding", "imagen", "veo", "tts", "transcribe", "live", "image", "audio", "robotics")):
                continue
            if methods and not any("generateContent" in str(act) for act in methods):
                continue
            found.append(name)
            if len(found) >= 4:
                break
    except Exception:
        pass
    _DISCOVERED_MODELS_CACHE[api_key] = found
    return found


def _candidate_models(api_key: str, primary_model: str, fallback_model: str) -> List[str]:
    """Order candidate models based on API key type (public AIza vs AI Studio proxy)."""
    if api_key.startswith("AIza"):
        # Standard Gemini Developer API keys (used on Render/external hosts) serve gemini-2.5-* reliably
        ordered = [
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            primary_model,
            fallback_model,
            "gemini-4-hydrogen",
            "gemini-3.1-flash-lite",
        ]
    else:
        ordered = [
            primary_model,
            fallback_model,
            "gemini-4-hydrogen",
            "gemini-3.1-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
        ]

    deduped: List[str] = []
    for m in ordered:
        if m and m not in deduped:
            deduped.append(m)

    now = time.monotonic()
    healthy = [m for m in deduped if _MODEL_COOLDOWN_UNTIL.get(m, 0.0) <= now]
    cooling = [m for m in deduped if m not in healthy]
    return healthy + cooling


def _generate_with_failover(
    *,
    api_key: str,
    contents: Any,
    system_instruction: str,
    primary_model: str,
    fallback_model: str = "gemini-3.1-flash-lite",
    thinking_level: str = "LOW",
) -> str:
    """
    Execute generate_content with automatic failover across active Gemini text models
    when a single endpoint returns 404, 503 high-demand spikes, or 429 limits.
    """
    from google.genai import types

    client = _get_genai_client(api_key)
    candidates = _candidate_models(api_key, primary_model, fallback_model)

    last_exc: Optional[Exception] = None
    tried: set[str] = set()

    def _attempt(model_name: str) -> Optional[str]:
        nonlocal last_exc
        tried.add(model_name)
        try:
            cfg = _build_generate_config(
                types,
                system_instruction=system_instruction,
                model_name=model_name,
                thinking_level=thinking_level,
            )
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=cfg,
            )
            text = (response.text or "").strip()
            if not text:
                raise ValueError(f"Empty response returned by {model_name}.")
            _MODEL_COOLDOWN_UNTIL.pop(model_name, None)
            return text
        except Exception as exc:
            last_exc = exc
            err_s = str(exc)
            if "403" in err_s or "PERMISSION_DENIED" in err_s or "API_KEY_INVALID" in err_s:
                raise
            if "404" in err_s or "NOT_FOUND" in err_s:
                _MODEL_COOLDOWN_UNTIL[model_name] = time.monotonic() + _COOLDOWN_NOT_FOUND_SECONDS
            elif any(code in err_s for code in ("503", "500", "UNAVAILABLE", "INTERNAL", "429", "RESOURCE_EXHAUSTED")):
                _MODEL_COOLDOWN_UNTIL[model_name] = time.monotonic() + _COOLDOWN_TRANSIENT_SECONDS
            return None

    for model_name in candidates:
        res = _attempt(model_name)
        if res is not None:
            return res

    # Last-resort dynamic discovery for keys with custom regional/preview model availability
    for discovered in _discover_available_gemini_models(client, api_key):
        if discovered not in tried:
            res = _attempt(discovered)
            if res is not None:
                return res

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No Gemini model candidates available.")


def _offline_chat_fallback(
    *,
    user_text: str,
    scan_context: Optional[Dict[str, Any]],
    reason: str,
) -> str:
    """Provide useful PlantVillage catalog / greeting guidance if remote AI endpoints are temporarily unavailable."""
    from modules.disease_catalog import get_disease_info, list_all_catalog_entries

    q = user_text.strip().lower()
    if re.fullmatch(r"(hi+|hello+|hey+|namaste|good\s*(morning|afternoon|evening)|how\s+are\s+you\??)[!.\s]*", q):
        ctx_line = ""
        if scan_context:
            ctx_line = (
                f"\n\nI see your latest leaf scan: **{scan_context.get('plant_species')} — "
                f"{scan_context.get('disease_name')}** ({scan_context.get('confidence_pct')}% confidence). "
                "Ask me about symptoms, organic sprays, or prevention steps!"
            )
        return (
            "Hello! I am your **AgroVision AI Agronomist**.\n\n"
            "You can ask me about any crop disease (Tomato, Potato, Apple, Corn, Grape, etc.), "
            "organic/IPM sprays, or how to treat your latest leaf scan."
            f"{ctx_line}\n\n"
            f"> *Note: {reason} Using local agronomic assistant mode.*"
        )

    # Search matching PlantVillage entry from user prompt or attached scan context
    matched = None
    if scan_context and scan_context.get("predicted_class"):
        matched = get_disease_info(str(scan_context["predicted_class"]))
    if matched is None:
        tokens = [t for t in re.findall(r"[a-z]+", q) if len(t) >= 3]
        best_score = 0
        for entry in list_all_catalog_entries():
            title_blob = f"{entry['plant']} {entry['disease']}".lower()
            detail_blob = f"{entry['pathogen']} {entry['symptoms']}".lower()
            score = sum(5 for tok in tokens if tok in title_blob) + sum(
                1 for tok in tokens if tok in detail_blob
            )
            if score > best_score:
                best_score = score
                matched = entry

    if matched:
        tips = "\n".join(f"- {tip}" for tip in matched.get("prevention", []))
        return (
            f"### {matched['plant']} — {matched['disease']}\n"
            f"- **Pathogen:** {matched['pathogen']} | **Risk Level:** {matched['severity']}\n"
            f"- **Symptoms:** {matched['symptoms']}\n"
            f"- **Causes:** {matched['causes']}\n\n"
            f"**Recommended Organic & IPM Management:**\n{tips}\n\n"
            f"> *Note: {reason} Response served from verified PlantVillage catalog.*"
        )

    return (
        f"> **Temporary Cloud AI Fallback:** {reason}\n\n"
        "Ask about a specific crop or disease (for example: *Tomato Early Blight*, *Potato Late Blight*, "
        "*Apple Scab*, or *Corn Common Rust*) and I can provide pathogen details and organic/IPM prevention steps."
    )


def generate_agronomic_guidance(
    *,
    plant_species: str,
    disease_name: str,
    predicted_class: str,
    is_healthy: bool,
    confidence: float,
    opencv_features: Dict[str, Any],
) -> Tuple[bool, str]:
    """
    Generate detailed agronomic explanations, treatment options, and prevention guidance
    grounded strictly in the TensorFlow CNN prediction and OpenCV leaf measurements.
    """
    from modules.disease_catalog import get_disease_info

    catalog = get_disease_info(predicted_class)
    api_key = _get_api_key()
    primary_model = get_gemini_model()

    if not api_key:
        fallback = _format_local_fallback(
            catalog=catalog,
            confidence=confidence,
            opencv_features=opencv_features,
            reason="No `GEMINI_API_KEY` configured in `.env`. Showing verified PlantVillage agronomic catalog guidance.",
        )
        return False, fallback

    try:
        healthy_pct = opencv_features.get("healthy_green_pct", 0.0)
        lesion_pct = opencv_features.get("lesion_pct", 0.0)
        lesion_regions = opencv_features.get("lesion_region_count", 0)
        exg = opencv_features.get("excess_green_index", 0.0)

        prompt = (
            f"You are an expert agricultural pathologist advising a farmer or agronomist.\n"
            f"A trained TensorFlow/Keras CNN classified a leaf image with the following verified results:\n"
            f"- Crop / Plant Species: {plant_species}\n"
            f"- CNN Classification: {disease_name} ({predicted_class})\n"
            f"- Health Status: {'Healthy' if is_healthy else 'Diseased'}\n"
            f"- CNN Confidence: {confidence * 100:.2f}%\n"
            f"- OpenCV Healthy Green Tissue Ratio: {healthy_pct}%\n"
            f"- OpenCV Chlorotic/Necrotic Lesion Ratio: {lesion_pct}% ({lesion_regions} lesion regions)\n"
            f"- OpenCV Excess Green Index: {exg}\n\n"
            f"Do NOT re-classify or contradict the CNN detection. Provide a concise, practical, "
            f"well-structured agronomic briefing with these 4 sections in Markdown:\n"
            f"1. **Diagnosis & Leaf Condition Interpretation** (interpret the CNN finding + OpenCV lesion severity)\n"
            f"2. **Causal Pathogen & Spread Mechanism**\n"
            f"3. **Immediate Action & Treatment Recommendations** (both organic/cultural and targeted options)\n"
            f"4. **Long-Term Prevention & Field Hygiene**"
        )

        text = _generate_with_failover(
            api_key=api_key,
            contents=prompt,
            system_instruction=(
                "Provide accurate, concise, field-ready agricultural pathology guidance. "
                "Keep recommendations safe, practical, and aligned with integrated pest management (IPM)."
            ),
            primary_model=primary_model,
            fallback_model="gemini-3.1-flash-lite",
            thinking_level="LOW",
        )
        return True, text

    except Exception as exc:
        reason = _friendly_api_error(exc, primary_model)
        fallback = _format_local_fallback(
            catalog=catalog,
            confidence=confidence,
            opencv_features=opencv_features,
            reason=reason,
        )
        return False, fallback


def send_chat_turn(
    *,
    messages: List[Dict[str, Any]],
    role_name: str,
    scan_context: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str]:
    """
    Send a multi-turn conversation history to Gemini with role-based system instructions.
    `messages` is a list of {"role": "user" | "assistant", "content": str, ...}.
    Returns (success: bool, assistant_reply: str).
    """
    role_cfg = CHATBOT_ROLES.get(role_name, next(iter(CHATBOT_ROLES.values())))
    model_name = role_cfg["model"]
    fallback_model = role_cfg.get("fallback_model", "gemini-3.1-flash-lite")
    thinking_level = role_cfg.get("thinking_level", "LOW")
    sys_instruction = role_cfg["system_instruction"]

    if scan_context:
        sys_instruction += (
            f"\n\nActive Leaf Scan Context (from TensorFlow CNN + OpenCV):\n"
            f"- Crop: {scan_context.get('plant_species')}\n"
            f"- Diagnosis: {scan_context.get('disease_name')} ({scan_context.get('predicted_class')})\n"
            f"- CNN Confidence: {scan_context.get('confidence_pct')}%\n"
            f"- Healthy Green Area: {scan_context.get('healthy_green_pct')}%\n"
            f"- Lesion Area: {scan_context.get('lesion_pct')}%\n"
        )

    latest_user = ""
    for msg in reversed(messages):
        if msg.get("role") == "user" and str(msg.get("content", "")).strip():
            latest_user = str(msg["content"]).strip()
            break

    api_key = _get_api_key()
    if not api_key:
        return False, _offline_chat_fallback(
            user_text=latest_user,
            scan_context=scan_context,
            reason="`GEMINI_API_KEY` is not configured in environment.",
        )

    try:
        from google.genai import types

        # Filter out prior error/offline turns and keep recent window for crisp multi-turn latency
        clean_messages = [
            msg
            for msg in messages
            if not msg.get("is_error") and str(msg.get("content", "")).strip()
        ][-16:]

        contents = []
        for msg in clean_messages:
            api_role = "model" if msg["role"] == "assistant" else "user"
            contents.append(
                types.Content(
                    role=api_role,
                    parts=[types.Part.from_text(text=str(msg["content"]))],
                )
            )

        if not contents:
            return False, "Please enter a question to start the agronomy consultation."

        reply = _generate_with_failover(
            api_key=api_key,
            contents=contents,
            system_instruction=sys_instruction,
            primary_model=model_name,
            fallback_model=fallback_model,
            thinking_level=thinking_level,
        )
        return True, reply

    except Exception as exc:
        err_msg = _friendly_api_error(exc, model_name)
        return False, _offline_chat_fallback(
            user_text=latest_user,
            scan_context=scan_context,
            reason=err_msg,
        )


def _format_local_fallback(
    *,
    catalog: Dict[str, Any],
    confidence: float,
    opencv_features: Dict[str, Any],
    reason: str,
) -> str:
    """Build structured scientific guidance from the local catalog when the API is unavailable."""
    prevention_bullets = "\n".join(f"- {item}" for item in catalog.get("prevention", []))
    return (
        f"> **Notice:** {reason}\n\n"
        f"### 1. Diagnosis & Leaf Condition\n"
        f"- **Detected Condition:** {catalog['plant']} — {catalog['disease']} ({confidence * 100:.2f}% CNN confidence)\n"
        f"- **Causal Agent:** {catalog['pathogen']}\n"
        f"- **Estimated Severity Risk:** {catalog['severity']}\n"
        f"- **OpenCV Tissue Analysis:** {opencv_features.get('healthy_green_pct', 0)}% healthy green area, "
        f"{opencv_features.get('lesion_pct', 0)}% lesion/chlorotic area.\n\n"
        f"### 2. Symptoms & Causes\n"
        f"- **Symptoms:** {catalog['symptoms']}\n"
        f"- **Root Causes:** {catalog['causes']}\n\n"
        f"### 3. Recommended Prevention & Management\n"
        f"{prevention_bullets}"
    )
