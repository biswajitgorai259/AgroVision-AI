"""
Modular Streamlit page renderers for AgroVision AI.
Pages:
  1. Dashboard
  2. Disease Detection
  3. Image Processing
  4. Disease Information
  5. AI Agronomist Chat
  6. Analytics
  7. About
"""

from __future__ import annotations

import hashlib
import html
import json
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import streamlit as st

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go

from config import (
    ALLOWED_EXTENSIONS,
    APP_NAME,
    APP_VERSION,
    MAX_UPLOAD_MB,
    SAMPLE_IMAGES_DIR,
    SUPPORTED_PLANT_SPECIES,
    UPLOADS_DIR,
)


def _is_dark_mode() -> bool:
    return bool(st.session_state.get("dark_mode_toggle", False))


def _apply_plotly_theme(fig: "go.Figure", **layout_kwargs) -> "go.Figure":
    dark = _is_dark_mode()
    font_color = "#E6F4EC" if dark else "#132A1E"
    grid_color = "rgba(152, 184, 167, 0.16)" if dark else "rgba(19, 42, 30, 0.08)"
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans", color=font_color),
        title_font=dict(color=font_color),
        xaxis=dict(gridcolor=grid_color),
        yaxis=dict(gridcolor=grid_color),
        **layout_kwargs,
    )
    return fig


def _kpi_card(label: str, value: str, subtext: str) -> None:
    st.markdown(
        f"""
        <div class="agro-kpi">
            <div class="agro-kpi-label">{label}</div>
            <div class="agro-kpi-value">{value}</div>
            <div class="agro-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_themed_table(df: "pd.DataFrame") -> None:
    """Render a clean, XSS-safe, theme-aware HTML table that adapts to Light & Dark Mode."""
    headers = [str(col) for col in df.columns]
    rows = [row.tolist() for _, row in df.iterrows()]
    _render_themed_table_rows(headers, rows)


def _render_themed_table_rows(headers: list[str], rows: list[list[object]]) -> None:
    """Render an XSS-safe, theme-aware HTML table directly from Python lists without pandas."""
    th_html = "".join(f"<th>{html.escape(str(col))}</th>" for col in headers)
    rows_html = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(val))}</td>" for val in row)
        rows_html.append(f"<tr>{cells}</tr>")
    body = "".join(rows_html)
    st.markdown(
        f'<div class="agro-table-wrap"><table class="agro-table"><thead><tr>{th_html}</tr></thead><tbody>{body}</tbody></table></div>',
        unsafe_allow_html=True,
    )


def _render_dashboard_donut_svg(healthy: int, diseased: int) -> None:
    """Render an instant (<1KB) theme-aware SVG donut chart instead of loading 3.5MB Plotly.js on Home."""
    total = max(1, healthy + diseased)
    h_pct = (healthy / total) * 100.0
    d_pct = 100.0 - h_pct
    radius = 42.0
    circ = 2.0 * 3.14159265 * radius
    h_dash = circ * (h_pct / 100.0)
    d_dash = circ - h_dash
    st.markdown(
        f"""
        <div class="agro-card" style="padding: 1rem 1.2rem;">
            <div style="font-weight: 700; font-size: 0.95rem; color: var(--agro-heading); margin-bottom: 0.75rem;">
                Healthy vs. Diseased Ratio
            </div>
            <div style="display:flex; align-items:center; gap:1.4rem; flex-wrap:wrap;">
                <svg width="116" height="116" viewBox="0 0 116 116" aria-label="Healthy vs Diseased Ratio">
                    <circle cx="58" cy="58" r="{radius}" fill="none" stroke="#DC2626" stroke-width="16" />
                    <circle cx="58" cy="58" r="{radius}" fill="none" stroke="#2D6A4F" stroke-width="16"
                        stroke-dasharray="{h_dash:.2f} {d_dash:.2f}"
                        transform="rotate(-90 58 58)" />
                    <text x="58" y="55" text-anchor="middle" fill="currentColor" font-size="15" font-weight="800">{h_pct:.0f}%</text>
                    <text x="58" y="71" text-anchor="middle" fill="var(--agro-muted)" font-size="10">Healthy</text>
                </svg>
                <div style="font-size:0.9rem; line-height:1.8;">
                    <div><span style="display:inline-block;width:10px;height:10px;border-radius:3px;background:#2D6A4F;margin-right:6px;"></span><strong>Healthy:</strong> {healthy} ({h_pct:.1f}%)</div>
                    <div><span style="display:inline-block;width:10px;height:10px;border-radius:3px;background:#DC2626;margin-right:6px;"></span><strong>Diseased:</strong> {diseased} ({d_pct:.1f}%)</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_top3_bars_card(top_3: list[dict]) -> None:
    """Render Top-3 CNN Softmax Probabilities as a lightweight, theme-aware HTML/CSS bar card (0KB JS)."""
    bars_html = []
    for item in top_3:
        lbl = html.escape(f"{item['plant']} — {item['disease']}")
        pct = max(0.0, min(100.0, float(item["confidence"]) * 100.0))
        bars_html.append(
            f"""
            <div style="margin-bottom: 0.72rem;">
                <div style="display:flex; justify-content:space-between; font-size:0.86rem; margin-bottom:0.24rem; color:var(--agro-text);">
                    <span style="font-weight:600;">{lbl}</span>
                    <strong style="color:var(--agro-heading);">{pct:.2f}%</strong>
                </div>
                <div style="width:100%; height:10px; background:var(--agro-mint-soft); border:1px solid var(--agro-border); border-radius:999px; overflow:hidden;">
                    <div style="width:{pct:.2f}%; height:100%; background:linear-gradient(90deg, #40916C 0%, #2D6A4F 100%); border-radius:999px;"></div>
                </div>
            </div>
            """
        )
    st.markdown(
        f"""
        <div class="agro-card" style="padding: 1.05rem 1.2rem;">
            <div style="font-weight:700; font-size:0.98rem; color:var(--agro-heading); margin-bottom:0.85rem;">
                Top-3 CNN Softmax Probabilities
            </div>
            {''.join(bars_html)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_rgb_histogram_svg(denoised_rgb: "np.ndarray") -> None:
    """Render an instant (<2KB) theme-aware SVG RGB intensity curve without loading 3.5MB Plotly.js."""
    import cv2
    import numpy as np

    w, h = 520, 220
    pad_l, pad_r, pad_t, pad_b = 36, 14, 18, 28
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    channels = [("Red", "#DC2626"), ("Green", "#16A34A"), ("Blue", "#2563EB")]
    hists = [cv2.calcHist([denoised_rgb], [idx], None, [64], [0, 256]).flatten() for idx in range(3)]
    max_val = max(1.0, float(max(np.max(hc) for hc in hists)))

    paths_svg = []
    for (_, color), hc in zip(channels, hists):
        pts = []
        for i, val in enumerate(hc):
            x = pad_l + (i / 63.0) * plot_w
            y = pad_t + plot_h - (float(val) / max_val) * plot_h
            pts.append(f"{x:.1f},{y:.1f}")
        line_pts = " ".join(pts)
        area_pts = f"{pad_l:.1f},{pad_t + plot_h:.1f} {line_pts} {pad_l + plot_w:.1f},{pad_t + plot_h:.1f}"
        paths_svg.append(
            f'<polygon points="{area_pts}" fill="{color}" fill-opacity="0.16" />'
            f'<polyline points="{line_pts}" fill="none" stroke="{color}" stroke-width="2.1" stroke-linejoin="round" />'
        )

    grid_svg = "".join(
        f'<line x1="{pad_l}" y1="{pad_t + plot_h * frac:.1f}" x2="{w - pad_r}" y2="{pad_t + plot_h * frac:.1f}" '
        f'stroke="currentColor" stroke-opacity="0.12" stroke-dasharray="3 3" />'
        for frac in (0.0, 0.33, 0.66, 1.0)
    )
    st.markdown(
        f"""
        <div class="agro-card" style="padding: 1rem 1.15rem;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.5rem;">
                <strong style="font-size:0.95rem; color:var(--agro-heading);">Denoised Leaf RGB Intensity Histogram</strong>
                <div style="font-size:0.78rem; color:var(--agro-muted); display:flex; gap:0.85rem;">
                    <span><span style="color:#DC2626;">●</span> Red</span>
                    <span><span style="color:#16A34A;">●</span> Green</span>
                    <span><span style="color:#2563EB;">●</span> Blue</span>
                </div>
            </div>
            <svg viewBox="0 0 {w} {h}" width="100%" style="display:block; color:var(--agro-text);" role="img" aria-label="RGB Intensity Histogram">
                {grid_svg}
                {''.join(paths_svg)}
                <text x="{pad_l}" y="{h - 8}" font-size="10" fill="var(--agro-muted)">0</text>
                <text x="{pad_l + plot_w / 2:.1f}" y="{h - 8}" text-anchor="middle" font-size="10" fill="var(--agro-muted)">Pixel Intensity (0–255)</text>
                <text x="{w - pad_r}" y="{h - 8}" text-anchor="end" font-size="10" fill="var(--agro-muted)">255</text>
            </svg>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _save_upload_thumbnail(rgb_image: "np.ndarray", orig_name: str) -> Optional[str]:
    """Save a compact 256px JPEG thumbnail locally for History preview."""
    import cv2

    try:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        safe_stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in Path(orig_name).stem)[:32]
        filename = f"{safe_stem}_{uuid.uuid4().hex[:8]}.jpg"
        out_path = UPLOADS_DIR / filename
        resized = cv2.resize(rgb_image, (256, 256), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return str(out_path)
    except OSError:
        return None


def _list_sample_files():
    if not SAMPLE_IMAGES_DIR.exists():
        return []
    return sorted(
        f
        for f in SAMPLE_IMAGES_DIR.iterdir()
        if f.is_file() and f.suffix.lower().lstrip(".") in ALLOWED_EXTENSIONS
    )


# ---------------------------------------------------------------------------
# 1. DASHBOARD
# ---------------------------------------------------------------------------
def render_dashboard() -> None:
    from modules.ai_advisor import is_ai_configured
    from modules.database import (
        get_dashboard_snapshot,
        get_last_db_error,
        is_db_configured,
    )
    from modules.model_service import is_model_ready, load_training_metrics

    st.markdown(
        f"""
        <div class="agro-hero">
            <h1>🌿 {APP_NAME} — Crop Health Command Center</h1>
            <p>
                Real-time plant leaf disease screening powered by OpenCV HSV segmentation,
                a trained TensorFlow/Keras MobileNetV2 CNN on PlantVillage imagery, PostgreSQL persistence,
                and AI-assisted agronomic recommendations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stats, recent_rows = get_dashboard_snapshot(limit=8)
    metrics = load_training_metrics()
    model_ready = is_model_ready()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card(
            "Total Leaf Scans",
            f"{stats['total_scans']}",
            f"{stats['unique_crops']} crop species analyzed",
        )
    with c2:
        _kpi_card(
            "Healthy Detections",
            f"{stats['healthy_count']}",
            f"{stats['healthy_rate']:.1f}% healthy rate" if stats["total_scans"] > 0 else "No scans recorded yet",
        )
    with c3:
        _kpi_card(
            "Diseased Detections",
            f"{stats['diseased_count']}",
            f"{stats['unique_diseases']} distinct diseases spotted",
        )
    with c4:
        val_acc_str = (
            f"{metrics['val_accuracy'] * 100:.2f}%"
            if metrics and "val_accuracy" in metrics
            else "Not Trained"
        )
        sub_str = (
            f"{metrics.get('num_classes', 0)} classes · {metrics.get('val_samples', 0)} val imgs"
            if metrics
            else "Run python train.py"
        )
        _kpi_card("CNN Validation Accuracy", val_acc_str, sub_str)

    st.write("")
    left, right = st.columns([1.25, 1])

    with left:
        st.markdown('<div class="agro-section-title">Recent Diagnostic Activity</div>', unsafe_allow_html=True)
        if not recent_rows:
            db_err = get_last_db_error()
            if db_err:
                st.info(db_err)
            elif not is_db_configured():
                st.info(
                    "PostgreSQL `DATABASE_URL` is not configured yet. Add your Render PostgreSQL URL to "
                    "`.env` or Render Environment Variables to store and display scan activity."
                )
            else:
                st.info(
                    "No leaf predictions stored in PostgreSQL yet. Open **Disease Detection** from the sidebar "
                    "to scan a leaf image (upload, camera, or PlantVillage test sample)."
                )
        else:
            headers = ["ID", "Timestamp", "Crop", "Diagnosis", "Status", "Confidence", "Lesion Area"]
            table_rows = [
                [
                    r["id"],
                    r["created_at"],
                    r["plant_species"],
                    r["disease_name"],
                    "✅ Healthy" if r["is_healthy"] else "⚠️ Diseased",
                    f"{float(r['confidence']) * 100:.1f}%",
                    f"{float(r['lesion_pct']):.1f}%",
                ]
                for r in recent_rows
            ]
            _render_themed_table_rows(headers, table_rows)

    with right:
        st.markdown('<div class="agro-section-title">System & Model Readiness</div>', unsafe_allow_html=True)
        with st.container(border=True):
            if model_ready and metrics:
                st.markdown(
                    f"""
                    - **CNN Status:** <span class="status-healthy">Loaded & Ready</span>
                    - **Architecture:** `{metrics.get('architecture', 'MobileNetV2')}`
                    - **Dataset:** {metrics.get('dataset', 'PlantVillage')}
                    - **Trained Classes:** `{metrics.get('num_classes', 0)}`
                    - **Real Val Accuracy:** `{metrics.get('val_accuracy', 0)*100:.2f}%` (Loss: `{metrics.get('val_loss', 0):.4f}`)
                    - **Trained At:** `{metrics.get('trained_at', 'N/A')}`
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.warning(
                    "Trained Keras model not found in `models/`. Run `python train.py` to train "
                    "on PlantVillage before running classifications."
                )

            ai_status = (
                '<span class="status-healthy">Configured (.env)</span>'
                if is_ai_configured()
                else '<span class="status-neutral">Fallback Catalog Mode (No Key)</span>'
            )
            st.markdown(f"- **AI Agronomic Advisor:** {ai_status}", unsafe_allow_html=True)
            st.markdown(
                f"- **OpenCV Pipeline:** <span class=\"status-healthy\">Active (HSV + Contours)</span>",
                unsafe_allow_html=True,
            )

        if stats["total_scans"] > 0:
            _render_dashboard_donut_svg(stats["healthy_count"], stats["diseased_count"])


# ---------------------------------------------------------------------------
# 2. DISEASE DETECTION
# ---------------------------------------------------------------------------
def render_disease_detection() -> None:
    from modules.ai_advisor import generate_agronomic_guidance
    from modules.database import get_last_db_error, insert_prediction, update_ai_explanation
    from modules.disease_catalog import get_disease_info, parse_plantvillage_label
    from modules.image_processing import decode_and_validate_image, process_leaf_image
    from modules.leaf_validator import (
        INVALID_IMAGE_MESSAGE,
        UNSUPPORTED_PLANT_MESSAGE,
        is_leaf_validator_ready,
        validate_plant_leaf,
    )
    from modules.model_service import is_model_ready, predict_leaf_disease

    st.markdown(
        """
        <div class="agro-hero">
            <h1>🔬 Plant Leaf Disease Detection</h1>
            <p>
                Upload a leaf photograph, capture via webcam, or test with a verified PlantVillage sample.
                OpenCV extracts leaf tissue features while the TensorFlow/Keras CNN classifies the disease.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not is_model_ready() or not is_leaf_validator_ready():
        st.error(
            "Required TensorFlow models (`plant_disease_model.keras` and `leaf_validator_model.keras`) "
            "were not found in `models/`. Run `python train.py` and `python train_leaf_validator.py`."
        )
        return

    input_mode = st.radio(
        "Select Leaf Image Source",
        options=["Upload Leaf Image", "Capture with Camera", "Use PlantVillage Sample"],
        horizontal=True,
        key="dd_input_mode",
    )

    file_bytes: Optional[bytes] = None
    filename: str = ""
    source_type: str = "upload"

    if input_mode == "Upload Leaf Image":
        uploaded = st.file_uploader(
            f"Upload a plant leaf image (JPG, PNG, BMP, WEBP — max {MAX_UPLOAD_MB} MB)",
            type=sorted(ALLOWED_EXTENSIONS),
            key="dd_file_uploader",
        )
        if uploaded is not None:
            size_mb = len(uploaded.getvalue()) / (1024 * 1024)
            if size_mb > MAX_UPLOAD_MB:
                st.error(f"File exceeds {MAX_UPLOAD_MB} MB limit ({size_mb:.2f} MB).")
                return
            file_bytes = uploaded.getvalue()
            filename = uploaded.name
            source_type = "upload"

    elif input_mode == "Capture with Camera":
        cam = st.camera_input("Point camera clearly at a single plant leaf", key="dd_camera_input")
        st.caption(
            "Mobile tip: If live camera preview is blocked by your browser/iframe, choose **Upload Leaf Image** "
            "and select your phone's Camera app directly."
        )
        if cam is not None:
            file_bytes = cam.getvalue()
            filename = "camera_capture.jpg"
            source_type = "camera"

    else:
        samples = _list_sample_files()
        if not samples:
            st.info("No sample images found in `data/samples/`. Upload or capture an image instead.")
        else:
            labels_map = {
                f"{' | '.join(parse_plantvillage_label(s.stem)[:2])} ({s.name})": s
                for s in samples
            }
            selected_label = st.selectbox(
                "Choose a PlantVillage test specimen",
                list(labels_map.keys()),
                key="dd_sample_select",
            )
            sample_path = labels_map[selected_label]
            file_bytes = sample_path.read_bytes()
            filename = sample_path.name
            source_type = "sample"

    if file_bytes is None:
        st.info("Select, upload, or capture a leaf image above to begin diagnosis.")
        return

    img_signature = f"{filename}:{len(file_bytes)}:{hashlib.blake2b(file_bytes, digest_size=12).hexdigest()}"
    preview_cache = st.session_state.get("decoded_preview_cache")
    if preview_cache and preview_cache.get("sig") == img_signature:
        rgb_img = preview_cache["rgb_img"]
        img_meta = preview_cache["img_meta"]
    else:
        try:
            rgb_img, img_meta = decode_and_validate_image(file_bytes)
        except ValueError as err:
            st.error(str(err))
            return
        st.session_state["decoded_preview_cache"] = {
            "sig": img_signature,
            "rgb_img": rgb_img,
            "img_meta": img_meta,
        }

    col_notes, col_btn = st.columns([3, 1])
    with col_notes:
        notes = st.text_input(
            "Optional Field Notes (plot, greenhouse block, symptoms)",
            placeholder="e.g., North Plot Row 4 — lower canopy leaf",
            key="dd_field_notes",
        )
    with col_btn:
        st.write("")
        st.write("")
        analyze_clicked = st.button(
            "🔍 Validate & Analyze Leaf",
            type="primary",
            use_container_width=True,
            key="dd_analyze_btn",
        )

    # Auto-run on button click or restore active validated result per unique image hash
    if analyze_clicked or st.session_state.get("active_scan_sig") == img_signature:
        if analyze_clicked or st.session_state.get("active_scan_sig") != img_signature:
            with st.spinner("Step 1/3: Running strict Plant Leaf validation model..."):
                leaf_check = validate_plant_leaf(rgb_img)

            # Gate 1: Reject ANY non-plant-leaf or ambiguous image immediately
            if not leaf_check.is_valid_leaf:
                st.session_state.pop("active_scan_sig", None)
                st.session_state.pop("active_scan_result", None)
                st.error(f"🚫 {INVALID_IMAGE_MESSAGE}")
                with st.expander("Validation Gate Details", expanded=True):
                    c_a, c_b, c_c = st.columns(3)
                    c_a.metric("Plant Leaf Probability", f"{leaf_check.leaf_probability*100:.1f}%")
                    c_b.metric("Non-Plant Leaf Probability", f"{leaf_check.non_leaf_probability*100:.1f}%")
                    c_c.metric(
                        "Detected Subject",
                        leaf_check.detected_imagenet_label.replace("_", " ").title(),
                    )
                    st.caption(
                        f"Gate Verdict: {leaf_check.rejection_reason} "
                        "Disease prediction and history logging were blocked."
                    )
                c_rej, _ = st.columns([1.1, 1.9])
                with c_rej:
                    st.image(rgb_img, caption=f"Rejected Input: {filename}", use_container_width=True)
                return

            # Gate 2: Check whether the valid plant leaf belongs to a supported PlantVillage crop
            with st.spinner("Step 2/3: Verifying supported plant species..."):
                pred = predict_leaf_disease(rgb_img)

            if not pred.is_supported_species:
                st.session_state.pop("active_scan_sig", None)
                st.session_state.pop("active_scan_result", None)
                st.warning(f"⚠️ {UNSUPPORTED_PLANT_MESSAGE}")
                st.info(
                    "**Supported Plant Categories (14 Crops):** "
                    + ", ".join(SUPPORTED_PLANT_SPECIES)
                )
                st.caption(
                    f"Leaf validator confirmed a plant leaf ({leaf_check.leaf_probability*100:.1f}%), "
                    f"but highest species match confidence ({pred.species_confidence*100:.1f}%) is below "
                    "the supported-plant threshold. No disease prediction or history entry was recorded."
                )
                c_unsup, _ = st.columns([1.1, 1.9])
                with c_unsup:
                    st.image(rgb_img, caption=f"Unsupported Plant Leaf: {filename}", use_container_width=True)
                return

            # Gate 3: Only validated & supported plant leaves proceed to OpenCV processing & PostgreSQL persistence
            st.session_state["last_rgb_image"] = rgb_img
            st.session_state["last_image_name"] = filename

            with st.spinner("Step 3/3: Running OpenCV segmentation & saving diagnosis..."):
                processed = process_leaf_image(rgb_img)

                thumb_path = _save_upload_thumbnail(rgb_img, filename)
                record_id = insert_prediction(
                    image_filename=filename,
                    image_path=thumb_path,
                    plant_species=pred.plant_species,
                    disease_name=pred.disease_name,
                    predicted_class=pred.predicted_class,
                    is_healthy=pred.is_healthy,
                    confidence=pred.confidence,
                    top_3=pred.top_3,
                    healthy_green_pct=processed.features["healthy_green_pct"],
                    lesion_pct=processed.features["lesion_pct"],
                    hsv_stats=processed.features["mean_hsv"],
                    source_type=source_type,
                    notes=notes.strip() or None,
                )

                st.session_state["active_scan_sig"] = img_signature
                st.session_state["active_scan_result"] = {
                    "record_id": record_id,
                    "processed": processed,
                    "pred": pred,
                    "leaf_check": leaf_check,
                    "img_meta": img_meta,
                    "ai_text": None,
                    "ai_ok": None,
                }

        res = st.session_state["active_scan_result"]
        processed = res["processed"]
        pred = res["pred"]
        leaf_check = res["leaf_check"]
        record_id = res["record_id"]

        st.success(
            f"✅ Validated Plant Leaf ({leaf_check.leaf_probability*100:.1f}% leaf confidence) · "
            f"Supported Species Confirmed ({pred.plant_species})"
        )

        # Visual Strip: Original -> Denoised -> Lesion Overlay
        st.markdown('<div class="agro-section-title">Visual Inspection & OpenCV Lesion Localization</div>', unsafe_allow_html=True)
        v1, v2, v3 = st.columns(3)
        with v1:
            st.image(processed.resized_rgb, caption=f"Input Leaf ({img_meta['original_width']}×{img_meta['original_height']} px)", use_container_width=True)
        with v2:
            st.image(processed.denoised_rgb, caption="Gaussian + Bilateral Denoised", use_container_width=True)
        with v3:
            st.image(processed.contour_overlay_rgb, caption="HSV Lesion Segmentation & Bounding Boxes", use_container_width=True)

        # Classification Result Banner
        st.markdown('<div class="agro-section-title">TensorFlow/Keras CNN Diagnosis</div>', unsafe_allow_html=True)
        badge = (
            '<span class="status-healthy">✅ HEALTHY SPECIMEN</span>'
            if pred.is_healthy
            else '<span class="status-diseased">⚠️ DISEASE DETECTED</span>'
        )
        d_left, d_right = st.columns([1.2, 1])
        with d_left:
            st.markdown(
                f"""
                <div class="agro-card">
                    <div style="margin-bottom:0.6rem;">{badge}</div>
                    <h3 style="margin:0 0 0.25rem 0; color:var(--agro-heading);">{pred.plant_species} — {pred.disease_name}</h3>
                    <p style="margin:0; color:var(--agro-muted); font-size:0.9rem;">
                        Class ID: <code>{pred.predicted_class}</code> · Model: <strong>{pred.model_architecture}</strong>
                    </p>
                    <hr style="border:none; border-top:1px solid var(--agro-border); margin:0.9rem 0;">
                    <div style="display:flex; gap:1.5rem; flex-wrap:wrap;">
                        <div><small style="color:var(--agro-muted);">CNN Confidence</small><br><strong style="font-size:1.25rem; color:var(--agro-heading);">{pred.confidence*100:.2f}%</strong></div>
                        <div><small style="color:var(--agro-muted);">Healthy Green Area</small><br><strong style="font-size:1.25rem; color:var(--agro-accent);">{processed.features['healthy_green_pct']:.1f}%</strong></div>
                        <div><small style="color:var(--agro-muted);">Lesion / Chlorotic Area</small><br><strong style="font-size:1.25rem; color:var(--agro-danger);">{processed.features['lesion_pct']:.1f}%</strong></div>
                        <div><small style="color:var(--agro-muted);">Inference Time</small><br><strong style="font-size:1.25rem; color:var(--agro-heading);">{pred.inference_ms:.1f} ms</strong></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with d_right:
            _render_top3_bars_card(pred.top_3)

        # Scientific Disease Profile
        info = get_disease_info(pred.predicted_class)
        with st.expander("📖 Scientific Disease Profile (PlantVillage Knowledge Base)", expanded=True):
            st.markdown(f"**Pathogen / Cause:** {info['pathogen']} &nbsp;|&nbsp; **Risk Level:** {info['severity']}")
            st.markdown(f"**Visual Symptoms:** {info['symptoms']}")
            st.markdown(f"**Favorable Causes:** {info['causes']}")
            st.markdown("**Key Prevention Steps:**")
            for p_step in info["prevention"]:
                st.markdown(f"- {p_step}")

        # AI Agronomic Advisor Section
        st.markdown('<div class="agro-section-title">🤖 AI Agronomic Advisor & Treatment Plan</div>', unsafe_allow_html=True)
        if res["ai_text"] is None:
            if st.button("✨ Generate AI Agronomic Recommendations", use_container_width=False):
                with st.spinner("Consulting Gemini Agronomic Advisor based on CNN & OpenCV results..."):
                    ok, ai_md = generate_agronomic_guidance(
                        plant_species=pred.plant_species,
                        disease_name=pred.disease_name,
                        predicted_class=pred.predicted_class,
                        is_healthy=pred.is_healthy,
                        confidence=pred.confidence,
                        opencv_features=processed.features,
                    )
                res["ai_ok"] = ok
                res["ai_text"] = ai_md
                update_ai_explanation(record_id, ai_md)
                st.rerun()
        else:
            with st.container(border=True):
                st.markdown(res["ai_text"])

        if record_id is not None:
            st.success(f"Prediction saved to PostgreSQL database (Record #{record_id}).")
        else:
            db_err = get_last_db_error()
            if db_err:
                st.info(f"Prediction completed (database persistence paused: {db_err})")
            else:
                st.info("Prediction completed. Configure `DATABASE_URL` to persist scan records to PostgreSQL.")
    else:
        c_prev, _ = st.columns([1.1, 1.9])
        with c_prev:
            st.image(
                rgb_img,
                caption=f"Preview: {filename} ({img_meta['original_width']}×{img_meta['original_height']} px)",
                use_container_width=True,
            )


# ---------------------------------------------------------------------------
# 3. IMAGE PROCESSING LAB
# ---------------------------------------------------------------------------
def render_image_processing() -> None:
    from modules.image_processing import decode_and_validate_image, process_leaf_image
    from modules.leaf_validator import INVALID_IMAGE_MESSAGE, is_leaf_validator_ready, validate_plant_leaf

    st.markdown(
        """
        <div class="agro-hero">
            <h1>🧪 OpenCV Image Processing & Feature Extraction Lab</h1>
            <p>
                Inspect each computer vision transformation interactively: resizing, noise removal,
                HSV color conversion, healthy/lesion segmentation masks, edge detection, and numerical feature extraction.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    default_ip_idx = 1 if ("last_rgb_image" in st.session_state and "ip_source_choice" not in st.session_state) else 0
    source_choice = st.radio(
        "Image Input",
        options=["Upload Custom Leaf", "Use Latest Scanned Leaf", "Use PlantVillage Sample"],
        index=default_ip_idx,
        horizontal=True,
        key="ip_source_choice",
    )

    rgb_img: Optional["np.ndarray"] = None
    img_name = ""
    img_sig = ""
    skip_validator = False

    if source_choice == "Upload Custom Leaf":
        up = st.file_uploader("Choose leaf image for OpenCV pipeline", type=sorted(ALLOWED_EXTENSIONS), key="cv_up")
        if up is not None:
            size_mb = len(up.getvalue()) / (1024 * 1024)
            if size_mb > MAX_UPLOAD_MB:
                st.error(f"File exceeds {MAX_UPLOAD_MB} MB limit ({size_mb:.2f} MB).")
                return
            raw_bytes = up.getvalue()
            img_name = up.name
            img_sig = f"up:{img_name}:{len(raw_bytes)}:{hashlib.blake2b(raw_bytes, digest_size=12).hexdigest()}"
            cached_dec = st.session_state.get("ip_decoded_cache")
            if cached_dec and cached_dec.get("sig") == img_sig:
                rgb_img = cached_dec["rgb_img"]
            else:
                try:
                    rgb_img, _ = decode_and_validate_image(raw_bytes)
                except ValueError as e:
                    st.error(str(e))
                    return
                st.session_state["ip_decoded_cache"] = {"sig": img_sig, "rgb_img": rgb_img}
    elif source_choice == "Use Latest Scanned Leaf":
        if "last_rgb_image" in st.session_state:
            rgb_img = st.session_state["last_rgb_image"]
            img_name = st.session_state.get("last_image_name", "Latest Scan")
            img_sig = f"latest:{st.session_state.get('active_scan_sig', img_name)}"
            skip_validator = True
        else:
            st.info("No recent scan in session yet. Upload an image or pick a PlantVillage sample.")
            return
    else:
        samples = _list_sample_files()
        if not samples:
            st.info("No samples in `data/samples/`. Please upload an image.")
            return
        sel = st.selectbox("Select sample leaf", [s.name for s in samples], key="cv_sample")
        img_name = sel
        img_sig = f"sample:{sel}"
        cached_dec = st.session_state.get("ip_decoded_cache")
        if cached_dec and cached_dec.get("sig") == img_sig:
            rgb_img = cached_dec["rgb_img"]
        else:
            chosen_path = SAMPLE_IMAGES_DIR / sel
            rgb_img, _ = decode_and_validate_image(chosen_path.read_bytes())
            st.session_state["ip_decoded_cache"] = {"sig": img_sig, "rgb_img": rgb_img}

    if rgb_img is None:
        st.info("Upload or select a leaf image to visualize the OpenCV stages.")
        return

    if not skip_validator and is_leaf_validator_ready():
        val_cache = st.session_state.get("ip_leaf_check_cache")
        if val_cache and val_cache.get("sig") == img_sig:
            leaf_check = val_cache["result"]
        else:
            with st.spinner("Validating plant leaf image..."):
                leaf_check = validate_plant_leaf(rgb_img)
            st.session_state["ip_leaf_check_cache"] = {"sig": img_sig, "result": leaf_check}

        if not leaf_check.is_valid_leaf:
            st.error(f"🚫 {INVALID_IMAGE_MESSAGE}")
            st.caption(
                f"Validation Gate Verdict: {leaf_check.rejection_reason} "
                f"(Plant Leaf confidence: {leaf_check.leaf_probability*100:.1f}%)"
            )
            c_ip_rej, _ = st.columns([1.1, 1.9])
            with c_ip_rej:
                st.image(rgb_img, caption=f"Rejected Input: {img_name}", use_container_width=True)
            return

    with st.expander("⚙️ Tune OpenCV Preprocessing & HSV Segmentation Parameters", expanded=True):
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            blur_k = st.slider("Gaussian Kernel Size", min_value=3, max_value=13, value=5, step=2)
        with p2:
            bilateral_d = st.slider("Bilateral Filter Diameter", min_value=3, max_value=13, value=7, step=2)
        with p3:
            hue_range = st.slider("Healthy Green Hue Range (OpenCV 0–179)", min_value=15, max_value=115, value=(28, 95))
        with p4:
            lesion_sat_min = st.slider("Lesion Min Saturation", min_value=10, max_value=100, value=35)

    res = process_leaf_image(
        rgb_img,
        blur_kernel=blur_k,
        bilateral_d=bilateral_d,
        hue_green_low=hue_range[0],
        hue_green_high=hue_range[1],
        lesion_sat_min=lesion_sat_min,
    )

    st.markdown(f"### Pipeline Stages — `{img_name}`")
    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        st.image(res.resized_rgb, caption="1. Resized Input (224×224 RGB)", use_container_width=True)
    with r1c2:
        st.image(res.denoised_rgb, caption="2. Noise Removal (Gaussian + Bilateral)", use_container_width=True)
    with r1c3:
        st.image(res.hue_channel_vis, caption="3a. HSV Hue Channel Map", use_container_width=True)

    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        st.image(res.sat_channel_vis, caption="3b. HSV Saturation Channel", use_container_width=True)
    with r2c2:
        st.image(res.segmented_healthy_rgb, caption="4a. Healthy Chlorophyll Segmentation", use_container_width=True)
    with r2c3:
        st.image(res.segmented_lesion_rgb, caption="4b. Diseased / Chlorotic Lesion Mask", use_container_width=True)

    r3c1, r3c2 = st.columns(2)
    with r3c1:
        st.image(res.contour_overlay_rgb, caption="5a. Lesion Contours & Bounding Boxes", use_container_width=True)
    with r3c2:
        st.image(res.edge_map_rgb, caption="5b. Canny Edge Map (Texture & Venation)", use_container_width=True)

    # Quantitative Features & Histogram
    st.markdown('<div class="agro-section-title">Extracted Quantitative Features</div>', unsafe_allow_html=True)
    f = res.features
    fc1, fc2 = st.columns([1, 1.35])
    with fc1:
        feat_rows = [
            ["Dimensions", f"{f['image_width']} × {f['image_height']} px"],
            ["Leaf Foreground Coverage", f"{f['leaf_coverage_pct']}%"],
            ["Healthy Green Tissue", f"{f['healthy_green_pct']}%"],
            ["Lesion / Chlorotic Area", f"{f['lesion_pct']}%"],
            ["Detected Lesion Contours", f"{f['lesion_region_count']}"],
            ["Excess Green Index (ExG)", f"{f['excess_green_index']}"],
            ["Edge Density (Canny)", f"{f['edge_density_pct']}%"],
            ["Texture Sharpness (Laplacian Var)", f"{f['texture_sharpness']}"],
            ["Mean RGB", f"R={f['mean_rgb']['R']}, G={f['mean_rgb']['G']}, B={f['mean_rgb']['B']}"],
            ["Mean HSV", f"H={f['mean_hsv']['H']}, S={f['mean_hsv']['S']}, V={f['mean_hsv']['V']}"],
        ]
        _render_themed_table_rows(["OpenCV Feature", "Measured Value"], feat_rows)

    with fc2:
        _render_rgb_histogram_svg(res.denoised_rgb)


# ---------------------------------------------------------------------------
# 4. DISEASE INFORMATION
# ---------------------------------------------------------------------------
def render_disease_information() -> None:
    from modules.disease_catalog import list_all_catalog_entries

    st.markdown(
        """
        <div class="agro-hero">
            <h1>📚 PlantVillage Disease Encyclopedia</h1>
            <p>
                Explore all 38 PlantVillage crop-health classes, causal pathogens, foliar symptoms,
                environmental triggers, and evidence-based prevention practices.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    entries = list_all_catalog_entries()
    plants = sorted({str(e["plant"]) for e in entries})

    c1, c2, c3 = st.columns([2, 1.2, 1.2])
    with c1:
        q = st.text_input("Search disease, pathogen, or symptom", placeholder="e.g., Blight, Rust, Alternaria, Virus...")
    with c2:
        crop_filter = st.selectbox("Filter by Crop", ["All Crops"] + plants)
    with c3:
        health_filter = st.selectbox("Condition Type", ["All", "Diseased Only", "Healthy Only"])

    filtered = []
    for e in entries:
        if crop_filter != "All Crops" and e["plant"] != crop_filter:
            continue
        if health_filter == "Diseased Only" and e["is_healthy"]:
            continue
        if health_filter == "Healthy Only" and not e["is_healthy"]:
            continue
        if q.strip():
            blob = f"{e['plant']} {e['disease']} {e['pathogen']} {e['symptoms']} {e['causes']}".lower()
            if q.strip().lower() not in blob:
                continue
        filtered.append(e)

    st.caption(f"Showing **{len(filtered)}** of {len(entries)} PlantVillage classes.")

    for entry in filtered:
        badge_cls = "status-healthy" if entry["is_healthy"] else "status-diseased"
        badge_txt = "Healthy" if entry["is_healthy"] else f"Severity: {entry['severity']}"
        with st.expander(f"🌱 {entry['plant']} — {entry['disease']} ({entry['pathogen']})", expanded=False):
            st.markdown(f'<span class="{badge_cls}">{badge_txt}</span> &nbsp; Class: <code>{entry["raw_label"]}</code>', unsafe_allow_html=True)
            st.markdown(f"**Pathogen / Causal Agent:** {entry['pathogen']}")
            st.markdown(f"**Symptoms:** {entry['symptoms']}")
            st.markdown(f"**Causes & Favorable Conditions:** {entry['causes']}")
            st.markdown("**Prevention & Integrated Management:**")
            for tip in entry["prevention"]:
                st.markdown(f"- {tip}")


# ---------------------------------------------------------------------------
# 5. HISTORY
# ---------------------------------------------------------------------------
def render_history() -> None:
    from modules.database import (
        delete_all_predictions,
        delete_prediction,
        export_predictions_csv,
        get_distinct_plants,
        get_predictions,
    )

    st.markdown(
        """
        <div class="agro-hero">
            <h1>🗂️ Prediction History & Audit Log</h1>
            <p>
                Search, inspect, delete, and export your saved plant leaf diagnoses stored in PostgreSQL.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    f1, f2, f3, f4 = st.columns([2, 1.1, 1.2, 1.1])
    with f1:
        search_q = st.text_input("Search scans", placeholder="Filename, crop, disease, or notes...")
    with f2:
        status_f = st.selectbox("Status", ["All", "Healthy", "Diseased"])
    with f3:
        plants = ["All"] + get_distinct_plants()
        plant_f = st.selectbox("Crop Species", plants)
    with f4:
        st.write("")
        st.write("")
        df = get_predictions(search_query=search_q, status_filter=status_f, plant_filter=plant_f)
        csv_bytes = export_predictions_csv(df)
        st.download_button(
            "⬇️ Export CSV",
            data=csv_bytes,
            file_name="agrovision_predictions_export.csv",
            mime="text/csv",
            disabled=df.empty,
            use_container_width=True,
        )

    if df.empty:
        st.info("No matching prediction records found in PostgreSQL.")
        return

    st.caption(f"Found **{len(df)}** prediction record(s).")

    # Danger zone clear all
    with st.expander("🗑️ Manage Bulk History"):
        confirm_clear = st.checkbox("Confirm permanent deletion of all prediction records")
        if st.button("Delete All History", disabled=not confirm_clear):
            removed = delete_all_predictions()
            st.success(f"Removed {removed} record(s) from PostgreSQL.")
            st.rerun()

    for _, row in df.iterrows():
        is_h = bool(row["is_healthy"])
        icon = "✅" if is_h else "⚠️"
        header = (
            f"#{row['id']} · {icon} {row['plant_species']} — {row['disease_name']} "
            f"({row['confidence']*100:.1f}%) · {row['created_at']}"
        )
        with st.expander(header, expanded=False):
            c_img, c_meta, c_act = st.columns([1, 2.2, 0.7])
            with c_img:
                img_path = row["image_path"]
                if img_path and Path(img_path).exists():
                    st.image(img_path, caption=row["image_filename"], use_container_width=True)
                else:
                    st.caption(f"File: {row['image_filename']}")
            with c_meta:
                st.markdown(f"**CNN Class:** `{row['predicted_class']}`")
                st.markdown(
                    f"**Confidence:** `{row['confidence']*100:.2f}%` &nbsp;|&nbsp; "
                    f"**Healthy Green:** `{row['healthy_green_pct']:.1f}%` &nbsp;|&nbsp; "
                    f"**Lesion Area:** `{row['lesion_pct']:.1f}%`"
                )
                if row["notes"]:
                    st.markdown(f"**Field Notes:** {row['notes']}")
                try:
                    top3 = json.loads(row["top_3_json"])
                    top3_txt = " · ".join(f"{t['disease']} ({t['confidence']*100:.1f}%)" for t in top3)
                    st.markdown(f"**Top-3 Probabilities:** {top3_txt}")
                except Exception:
                    pass
                if row["ai_explanation"]:
                    with st.popover("View Saved AI Agronomic Advice"):
                        st.markdown(row["ai_explanation"])
            with c_act:
                if st.button("🗑️ Delete", key=f"del_{row['id']}", use_container_width=True):
                    delete_prediction(int(row["id"]))
                    st.rerun()


# ---------------------------------------------------------------------------
# 6. ANALYTICS
# ---------------------------------------------------------------------------
def render_analytics() -> None:
    import plotly.express as px
    import plotly.graph_objects as go

    from modules.database import get_predictions, is_db_configured
    from modules.model_service import load_class_names, load_training_metrics

    st.markdown(
        """
        <div class="agro-hero">
            <h1>📊 Agricultural Diagnostics & Model Analytics</h1>
            <p>
                Live statistics aggregated exclusively from your PostgreSQL scan history alongside
                real TensorFlow/Keras PlantVillage training & validation benchmarks.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_scans, tab_model = st.tabs(["📈 Scan & Disease Analytics", "🧠 CNN Training & Validation Metrics"])

    with tab_scans:
        df = get_predictions()
        if df.empty:
            if not is_db_configured():
                st.info("PostgreSQL `DATABASE_URL` is not configured yet. Configure `DATABASE_URL` and run a scan in **Disease Detection** to generate analytics.")
            else:
                st.info("No diagnostic records in PostgreSQL yet. Run at least one scan in **Disease Detection** to generate analytics.")
        else:
            df["status"] = df["is_healthy"].map({1: "Healthy", 0: "Diseased"})
            df["confidence_pct"] = (df["confidence"] * 100.0).round(2)

            c1, c2 = st.columns(2)
            with c1:
                status_counts = df["status"].value_counts().reset_index()
                status_counts.columns = ["Status", "Count"]
                fig1 = px.pie(
                    status_counts,
                    names="Status",
                    values="Count",
                    hole=0.55,
                    color="Status",
                    color_discrete_map={"Healthy": "#2D6A4F", "Diseased": "#DC2626"},
                    title="Healthy vs. Diseased Specimens",
                )
                _apply_plotly_theme(fig1)
                st.plotly_chart(fig1, use_container_width=True)

            with c2:
                diseased_df = df[df["is_healthy"] == 0]
                if diseased_df.empty:
                    st.info("All scanned specimens so far are healthy — zero disease occurrences to plot.")
                else:
                    dist = (
                        diseased_df.groupby(["plant_species", "disease_name"])
                        .size()
                        .reset_index(name="Detections")
                        .sort_values("Detections", ascending=True)
                    )
                    dist["Label"] = dist["plant_species"] + " — " + dist["disease_name"]
                    fig2 = px.bar(
                        dist,
                        x="Detections",
                        y="Label",
                        orientation="h",
                        color="Detections",
                        color_continuous_scale=["#95D5B2", "#2D6A4F", "#1B4332"],
                        title="Disease Distribution Across Scans",
                    )
                    _apply_plotly_theme(fig2, coloraxis_showscale=False)
                    st.plotly_chart(fig2, use_container_width=True)

            c3, c4 = st.columns(2)
            with c3:
                crop_health = df.groupby(["plant_species", "status"]).size().reset_index(name="Count")
                fig3 = px.bar(
                    crop_health,
                    x="plant_species",
                    y="Count",
                    color="status",
                    barmode="stack",
                    color_discrete_map={"Healthy": "#2D6A4F", "Diseased": "#DC2626"},
                    title="Crop-Wise Health Breakdown",
                    labels={"plant_species": "Crop Species"},
                )
                _apply_plotly_theme(fig3)
                st.plotly_chart(fig3, use_container_width=True)

            with c4:
                fig4 = px.scatter(
                    df,
                    x="lesion_pct",
                    y="confidence_pct",
                    color="status",
                    hover_data=["plant_species", "disease_name", "image_filename"],
                    color_discrete_map={"Healthy": "#2D6A4F", "Diseased": "#DC2626"},
                    title="OpenCV Lesion Area (%) vs. CNN Confidence (%)",
                    labels={"lesion_pct": "OpenCV Lesion Area (%)", "confidence_pct": "CNN Confidence (%)"},
                )
                _apply_plotly_theme(fig4)
                st.plotly_chart(fig4, use_container_width=True)

    with tab_model:
        metrics = load_training_metrics()
        if not metrics:
            st.warning("No `models/training_metrics.json` file found. Run `python train.py` to train and record real evaluation metrics.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                _kpi_card("Validation Accuracy", f"{metrics['val_accuracy']*100:.2f}%", "Measured on held-out validation split")
            with m2:
                _kpi_card("Validation Loss", f"{metrics['val_loss']:.4f}", "Sparse categorical cross-entropy")
            with m3:
                _kpi_card("Training Samples", f"{metrics['train_samples']}", f"{metrics['val_samples']} validation samples")
            with m4:
                _kpi_card("PlantVillage Classes", f"{metrics['num_classes']}", f"{metrics['epochs_completed']} epochs run")

            st.write("")
            hist = metrics.get("history", {})
            if hist and hist.get("accuracy"):
                epochs_x = list(range(1, len(hist["accuracy"]) + 1))
                hc1, hc2 = st.columns(2)
                with hc1:
                    fig_acc = go.Figure()
                    fig_acc.add_trace(go.Scatter(x=epochs_x, y=[v * 100 for v in hist["accuracy"]], mode="lines+markers", name="Train Accuracy", line=dict(color="#40916C", width=2.5)))
                    fig_acc.add_trace(go.Scatter(x=epochs_x, y=[v * 100 for v in hist["val_accuracy"]], mode="lines+markers", name="Val Accuracy", line=dict(color="#1B4332", width=2.5, dash="dash")))
                    _apply_plotly_theme(fig_acc, title="Training vs. Validation Accuracy (%)", xaxis_title="Epoch", yaxis_title="Accuracy (%)")
                    st.plotly_chart(fig_acc, use_container_width=True)
                with hc2:
                    fig_loss = go.Figure()
                    fig_loss.add_trace(go.Scatter(x=epochs_x, y=hist["loss"], mode="lines+markers", name="Train Loss", line=dict(color="#D97706", width=2.5)))
                    fig_loss.add_trace(go.Scatter(x=epochs_x, y=hist["val_loss"], mode="lines+markers", name="Val Loss", line=dict(color="#B91C1C", width=2.5, dash="dash")))
                    _apply_plotly_theme(fig_loss, title="Training vs. Validation Loss", xaxis_title="Epoch", yaxis_title="Loss")
                    st.plotly_chart(fig_loss, use_container_width=True)

            classes = load_class_names()
            if classes:
                with st.expander(f"View All {len(classes)} Trained PlantVillage Classes"):
                    st.write(classes)


# ---------------------------------------------------------------------------
# 7. ABOUT
# ---------------------------------------------------------------------------
def render_about() -> None:
    st.markdown(
        f"""
        <div class="agro-hero">
            <h1>🌱 About {APP_NAME} (v{APP_VERSION})</h1>
            <p>
                An end-to-end Smart Agriculture platform built strictly in Python for automated
                crop leaf disease diagnosis, computer vision inspection, and precision agronomy support.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    a1, a2 = st.columns(2)
    with a1:
        st.markdown(
            """
            <div class="agro-card">
                <h3 style="color:var(--agro-heading); margin-top:0;">🎯 Project Objectives</h3>
                <ul>
                    <li>Enable rapid, accessible screening of crop foliar diseases from standard smartphone or field camera images.</li>
                    <li>Combine interpretable <strong>OpenCV HSV segmentation</strong> (measuring healthy green vs. chlorotic/necrotic tissue) with a genuine <strong>TensorFlow/Keras CNN</strong> trained on the PlantVillage dataset.</li>
                    <li>Persist every diagnosis in a managed <strong>PostgreSQL</strong> database for longitudinal orchard/field monitoring and analytics.</li>
                    <li>Deliver actionable treatment and prevention plans via the <strong>Google Gemini API</strong> grounded strictly in the CNN detection.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            """
            <div class="agro-card">
                <h3 style="color:var(--agro-heading); margin-top:0;">🛠️ 100% Python Technology Stack</h3>
                <ul>
                    <li><strong>Frontend & App Framework:</strong> Streamlit (multi-page responsive Light & Dark Mode UI)</li>
                    <li><strong>Deep Learning:</strong> TensorFlow / Keras (MobileNetV2 Transfer Learning CNN)</li>
                    <li><strong>Computer Vision:</strong> OpenCV (Resizing, Gaussian & Bilateral Denoising, HSV Masking, Canny Edges, Contours)</li>
                    <li><strong>Data & Visualization:</strong> NumPy, Pandas, Plotly Express & Graph Objects</li>
                    <li><strong>Persistence & Security:</strong> PostgreSQL via SQLAlchemy & psycopg + python-dotenv (<code>.env</code>)</li>
                    <li><strong>Agronomic AI Advisory:</strong> Google GenAI Python SDK (with offline catalog fallback)</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="agro-card">
            <h3 style="color:var(--agro-heading); margin-top:0;">🔄 Diagnostic Workflow</h3>
            <p style="margin-bottom:0.4rem;">
                <strong>1. Image Acquisition & Validation:</strong> Uploaded or captured leaf images are decoded with OpenCV and validated for format and minimum resolution.<br>
                <strong>2. OpenCV Preprocessing & Feature Extraction:</strong> Images are resized to 224×224, denoised via Gaussian & Bilateral filters, converted to HSV, segmented into healthy chlorophyll and lesion regions, and quantified.<br>
                <strong>3. CNN Disease Classification:</strong> The preprocessed leaf tensor passes through the trained MobileNetV2 Keras model to produce calibrated Top-3 probabilities.<br>
                <strong>4. Agronomic AI Advisory & Persistence:</strong> Predictions and OpenCV metrics are saved to PostgreSQL and optionally enriched by Gemini AI for organic/chemical management and prevention guidance.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 8. AI AGRONOMIST CHAT (MULTI-TURN GEMINI CHATBOT)
# ---------------------------------------------------------------------------
def render_ai_chat() -> None:
    from modules.ai_advisor import CHATBOT_ROLES, send_chat_turn

    st.markdown(
        """
        <div class="agro-hero">
            <h1>💬 AI Agronomist Chat</h1>
            <p>
                Ask multi-turn follow-up questions about crop pathology, organic &amp; IPM treatments,
                prevention schedules, or your most recent CNN leaf diagnosis.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "agronomy_chat_history" not in st.session_state:
        st.session_state["agronomy_chat_history"] = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am your AgroVision AI Agronomy Specialist. Choose an advisor role above "
                    "and ask about any plant disease, treatment strategy, or your latest CNN leaf scan."
                ),
            }
        ]

    ctrl1, ctrl2, ctrl3 = st.columns([1.8, 1.3, 0.8])
    with ctrl1:
        selected_role = st.selectbox(
            "Advisor Role & Model Persona",
            options=list(CHATBOT_ROLES.keys()),
            key="chat_role_select",
        )
    with ctrl2:
        active_scan = st.session_state.get("active_scan_result")
        use_scan_ctx = st.checkbox(
            "Include latest CNN scan context",
            value=bool(active_scan),
            disabled=not bool(active_scan),
            help="Ground chat responses in your latest TensorFlow CNN prediction and OpenCV leaf metrics.",
        )
    with ctrl3:
        st.write("")
        st.write("")
        if st.button("🧹 Clear Chat", use_container_width=True):
            st.session_state["agronomy_chat_history"] = [
                {
                    "role": "assistant",
                    "content": "Conversation cleared. How can I assist with your crops today?",
                }
            ]
            st.rerun()

    scan_context = None
    if use_scan_ctx and active_scan:
        pred = active_scan["pred"]
        feats = active_scan["processed"].features
        scan_context = {
            "plant_species": pred.plant_species,
            "disease_name": pred.disease_name,
            "predicted_class": pred.predicted_class,
            "confidence_pct": round(pred.confidence * 100.0, 2),
            "healthy_green_pct": feats.get("healthy_green_pct", 0.0),
            "lesion_pct": feats.get("lesion_pct", 0.0),
        }
        st.info(
            f"Active scan attached: **{pred.plant_species} — {pred.disease_name}** "
            f"({pred.confidence * 100:.1f}% CNN confidence · {feats.get('lesion_pct', 0.0):.1f}% lesion area)"
        )

    # Scrollable chat thread container
    chat_container = st.container(height=430, border=True)
    with chat_container:
        for msg in st.session_state["agronomy_chat_history"]:
            avatar = "🌿" if msg["role"] == "assistant" else "🧑‍🌾"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])

    user_prompt = st.chat_input("Ask about symptoms, organic sprays, crop rotation, or prevention...")
    if user_prompt and user_prompt.strip():
        clean_prompt = user_prompt.strip()
        st.session_state["agronomy_chat_history"].append({"role": "user", "content": clean_prompt})

        with chat_container:
            with st.chat_message("user", avatar="🧑‍🌾"):
                st.markdown(clean_prompt)
            with st.chat_message("assistant", avatar="🌿"):
                with st.spinner("Thinking..."):
                    ok, reply = send_chat_turn(
                        messages=st.session_state["agronomy_chat_history"],
                        role_name=selected_role,
                        scan_context=scan_context,
                    )
                st.markdown(reply)

        st.session_state["agronomy_chat_history"].append(
            {"role": "assistant", "content": reply, "is_error": not ok}
        )

