"""
Strict Multi-Stage Plant Leaf Image Validation System.

Mandatory gate executed BEFORE image preprocessing or disease classification:
  1. Dedicated trained binary CNN (Plant Leaf vs Non-Plant Leaf)
  2. OpenCV color, texture, and document/screenshot structure analysis
  3. ImageNet-1K semantic object veto guard (catches humans, animals, vehicles,
     electronics, buildings, furniture, documents, flower heads, fruits, landscapes)
  4. Supported Plant Species verification (ensures valid leaf belongs to one of
     the 14 supported PlantVillage crop categories before issuing any diagnosis)
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from config import (
    IMAGE_SIZE,
    IMAGENET_CLASS_INDEX_PATH,
    IMAGENET_GUARD_TFLITE_PATH,
    LEAF_CONFIDENCE_THRESHOLD,
    LEAF_VALIDATOR_METRICS_PATH,
    LEAF_VALIDATOR_MODEL_PATH,
    LEAF_VALIDATOR_TFLITE_PATH,
    SPECIES_CONFIDENCE_THRESHOLD,
)
from modules.disease_catalog import parse_plantvillage_label


# Exact required user-facing messages
INVALID_IMAGE_MESSAGE = "Invalid Image! Please upload a clear plant leaf image to detect plant diseases."
UNSUPPORTED_PLANT_MESSAGE = (
    "Unsupported Plant! Please upload a leaf image from the supported plant categories."
)

# ImageNet-1K class keywords that clearly represent non-leaf objects/scenes
NON_LEAF_IMAGENET_KEYWORDS = {
    # Humans, faces & attire
    "person", "groom", "scuba_diver", "ballplayer", "sunglasses", "sunglass",
    "wig", "suit", "lab_coat", "trench_coat", "jean", "jersey", "bikini",
    "kimono", "academic_gown", "military_uniform", "bow_tie", "neck_brace",
    "oxygen_mask", "gasmask", "ski_mask", "shower_cap", "sombrero", "cowboy_hat",
    # Animals & birds
    "dog", "retriever", "terrier", "poodle", "spaniel", "shepherd", "pug",
    "beagle", "husky", "chihuahua", "cat", "tabby", "persian", "siamese", "lynx",
    "lion", "tiger", "leopard", "cheetah", "bear", "wolf", "fox", "deer",
    "horse", "zebra", "cow", "ox", "sheep", "goat", "pig", "elephant", "monkey",
    "gorilla", "chimpanzee", "bird", "robin", "jay", "eagle", "hawk", "owl",
    "duck", "goose", "swan", "parrot", "macaw", "penguin", "chicken", "hen",
    "rooster", "peacock", "flamingo", "pelican", "pigeon", "sparrow", "finch",
    "frog", "toad", "turtle", "snake", "lizard", "iguana", "crocodile", "fish",
    "goldfish", "shark", "whale", "dolphin", "crab", "lobster", "butterfly",
    # Vehicles
    "car", "cab", "convertible", "coupe", "limousine", "minivan", "jeep",
    "pickup", "racer", "sports_car", "wagon", "truck", "trailer", "van",
    "bus", "trolleybus", "motorcycle", "moped", "scooter", "bicycle", "bike",
    "unicycle", "train", "locomotive", "tram", "airplane", "airliner", "jet",
    "helicopter", "boat", "ship", "yacht", "canoe", "kayak", "submarine",
    # Electronics & devices
    "cellular_telephone", "ipod", "laptop", "notebook", "desktop_computer",
    "monitor", "screen", "television", "keyboard", "mouse", "printer", "camera",
    "reflex_camera", "polaroid", "microphone", "loudspeaker", "headphone",
    "remote_control", "joystick", "calculator", "hard_disc", "modem", "router",
    "oscilloscope", "watch", "digital_clock", "analog_clock", "toaster", "microwave",
    # Buildings, houses & furniture
    "castle", "palace", "church", "mosque", "temple", "monastery", "barn",
    "greenhouse", "boathouse", "cabin", "lighthouse", "skyscraper", "tower",
    "bridge", "viaduct", "fountain", "patio", "porch", "dining_table", "desk",
    "chair", "rocking_chair", "folding_chair", "barber_chair", "throne", "sofa",
    "couch", "studio_couch", "bookcase", "wardrobe", "bed", "crib", "lamp",
    # Documents, screenshots & diagrams
    "web_site", "menu", "book_jacket", "comic_book", "crossword_puzzle",
    "envelope", "binder", "jigsaw_puzzle", "scoreboard", "street_sign",
    "traffic_light", "digital_watch", "rule", "abacus",
    # Flowers without leaves
    "daisy", "yellow_lady's_slipper", "rose", "sunflower", "tulip", "orchid",
    "poppy", "hibiscus", "lotus", "marigold",
    # Fruits & food without leaves
    "banana", "strawberry", "orange", "lemon", "fig", "pineapple", "pomegranate",
    "granny_smith", "apple", "pear", "peach", "watermelon", "cantaloupe",
    "pizza", "hamburger", "cheeseburger", "hotdog", "sandwich", "ice_cream",
    "chocolate_sauce", "cup", "espresso", "coffee_mug", "plate", "bowl",
    # Landscapes & soil scenes
    "alp", "valley", "cliff", "volcano", "seashore", "lakeside", "sandbar",
    "promontory", "coral_reef", "geyser",
}


@dataclass
class LeafValidationResult:
    """Detailed outcome from the strict plant-leaf validation gate."""

    is_valid_leaf: bool
    leaf_probability: float
    non_leaf_probability: float
    opencv_passed: bool
    semantic_veto_triggered: bool
    detected_imagenet_label: str
    detected_imagenet_prob: float
    rejection_reason: str
    metrics: Dict[str, Any]


def is_leaf_validator_ready() -> bool:
    """Return True if the trained binary leaf validator model (TFLite or Keras) exists."""
    return LEAF_VALIDATOR_TFLITE_PATH.exists() or LEAF_VALIDATOR_MODEL_PATH.exists()


@st.cache_data(show_spinner=False)
def load_leaf_validator_metrics() -> Optional[Dict[str, Any]]:
    if not LEAF_VALIDATOR_METRICS_PATH.exists():
        return None
    try:
        with open(LEAF_VALIDATOR_METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _create_tflite_interpreter(model_path: Path):
    """Instantiate a lightweight LiteRT / TFLite interpreter without importing full TensorFlow when possible."""
    try:
        from ai_edge_litert.interpreter import Interpreter

        interp = Interpreter(model_path=str(model_path), num_threads=2)
    except ImportError:
        import os

        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import tensorflow as tf

        interp = tf.lite.Interpreter(model_path=str(model_path), num_threads=2)

    interp.allocate_tensors()
    return interp, threading.Lock(), interp.get_input_details()[0], interp.get_output_details()[0]


@st.cache_resource(show_spinner=False)
def _load_binary_validator_model():
    if LEAF_VALIDATOR_TFLITE_PATH.exists():
        try:
            interp, lock, inp, out = _create_tflite_interpreter(LEAF_VALIDATOR_TFLITE_PATH)
            return ("tflite", interp, lock, inp, out)
        except Exception:
            pass

    import os

    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf

    if not LEAF_VALIDATOR_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Binary leaf validator model not found at {LEAF_VALIDATOR_TFLITE_PATH} or {LEAF_VALIDATOR_MODEL_PATH}. "
            "Run 'python train_leaf_validator.py' first."
        )
    return ("keras", tf.keras.models.load_model(str(LEAF_VALIDATOR_MODEL_PATH), compile=False), None, None, None)


@st.cache_resource(show_spinner=False)
def _load_imagenet_guard():
    if IMAGENET_GUARD_TFLITE_PATH.exists() and IMAGENET_CLASS_INDEX_PATH.exists():
        try:
            interp, lock, inp, out = _create_tflite_interpreter(IMAGENET_GUARD_TFLITE_PATH)
            idx_map = json.loads(IMAGENET_CLASS_INDEX_PATH.read_text(encoding="utf-8"))
            return ("tflite", interp, lock, inp, out, idx_map)
        except Exception:
            pass

    import os

    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf

    return (
        "keras",
        tf.keras.applications.MobileNetV2(
            input_shape=(224, 224, 3),
            include_top=True,
            weights="imagenet",
        ),
        None,
        None,
        None,
        None,
    )


def _check_opencv_leaf_properties(rgb_image: np.ndarray) -> Tuple[bool, str, Dict[str, Any]]:
    """
    OpenCV structural and color-space validation (never relies on green color alone).
    Checks for degenerate flat images, grayscale/text documents, and UI screenshots.
    """
    resized = cv2.resize(rgb_image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

    mean_sat = float(np.mean(s))
    std_gray = float(np.std(gray))
    # Organic leaf hues in OpenCV HSV span yellow-brown-green-olive (H in 8..98) with non-trivial saturation
    organic_hue_mask = (h >= 8) & (h <= 98) & (s >= 22) & (v >= 20)
    organic_hue_ratio = float(np.mean(organic_hue_mask))

    # White/black document/UI background dominance
    white_bg_ratio = float(np.mean((s < 20) & (v > 225)))
    black_bg_ratio = float(np.mean(v < 22))

    # Straight horizontal/vertical edge density (characteristic of documents, tables, buildings, UI screenshots)
    edges = cv2.Canny(gray, 80, 180)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=70, minLineLength=65, maxLineGap=6)
    long_straight_lines = 0 if lines is None else len(lines)

    # Spatial neighbor correlation (~0.0 for random pixel noise, >0.8 for real natural leaf photos)
    g_f = gray.astype(np.float32)
    g_left = g_f[:, :-1].ravel()
    g_right = g_f[:, 1:].ravel()
    denom = float(np.std(g_left) * np.std(g_right))
    spatial_corr = float(np.mean((g_left - np.mean(g_left)) * (g_right - np.mean(g_right))) / denom) if denom > 1e-5 else 0.0

    metrics = {
        "mean_saturation": round(mean_sat, 2),
        "grayscale_std": round(std_gray, 2),
        "organic_hue_ratio": round(organic_hue_ratio, 4),
        "white_bg_ratio": round(white_bg_ratio, 4),
        "long_straight_lines": int(long_straight_lines),
        "spatial_correlation": round(spatial_corr, 4),
    }

    if std_gray < 8.0:
        return False, "Flat or blank image detected.", metrics

    if spatial_corr < 0.35:
        return False, "Corrupted or random pixel-noise image detected.", metrics

    # Reject grayscale / pale text documents & diagrams (keep threshold strict so real leaves on white paper pass to CNN)
    if mean_sat < 14.0 and organic_hue_ratio < 0.012:
        return False, "Grayscale or document-like low-saturation image detected.", metrics

    # Reject document/chart/UI screenshots with dominant white/black canvas and virtually no organic leaf tissue
    if (white_bg_ratio > 0.82 or black_bg_ratio > 0.88) and organic_hue_ratio < 0.012:
        return False, "Document, chart, or screenshot background detected.", metrics

    if long_straight_lines >= 26 and organic_hue_ratio < 0.015:
        return False, "Geometric architectural or UI screenshot grid detected.", metrics

    return True, "OpenCV leaf structure checks passed.", metrics


def _check_imagenet_semantic_guard(resized_rgb: np.ndarray) -> Tuple[bool, str, float]:
    """
    Use ImageNet-1K MobileNetV2 semantic classifier to detect non-leaf objects
    (humans, animals, vehicles, electronics, buildings, furniture, documents, flowers, fruits).
    Returns (veto_triggered, top_label, top_prob).
    """
    backend, model_or_interp, lock, inp, out, idx_map = _load_imagenet_guard()
    batch = ((resized_rgb.astype(np.float32) / 127.5) - 1.0)[None, ...]

    if backend == "tflite":
        with lock:
            model_or_interp.set_tensor(inp["index"], batch)
            model_or_interp.invoke()
            preds = np.asarray(model_or_interp.get_tensor(out["index"])[0], dtype=np.float64)
        top_5_idx = np.argsort(preds)[::-1][:5]
        decoded = [
            (str(idx_map[str(int(i))][0]), str(idx_map[str(int(i))][1]), float(preds[int(i)]))
            for i in top_5_idx
        ]
    else:
        from tensorflow.keras.applications.mobilenet_v2 import decode_predictions

        raw_preds = np.asarray(model_or_interp(batch, training=False))
        decoded = decode_predictions(raw_preds, top=5)[0]

    top_label = decoded[0][1]
    top_prob = float(decoded[0][2])

    non_leaf_mass = 0.0
    for _, lbl, prob in decoded:
        lbl_l = lbl.lower()
        if lbl_l in NON_LEAF_IMAGENET_KEYWORDS or any(kw in lbl_l for kw in NON_LEAF_IMAGENET_KEYWORDS):
            non_leaf_mass += float(prob)

    # Trigger semantic veto if top prediction is a clear non-leaf object or aggregate non-leaf mass is substantial
    top_is_non_leaf = (
        top_label.lower() in NON_LEAF_IMAGENET_KEYWORDS
        or any(kw in top_label.lower() for kw in NON_LEAF_IMAGENET_KEYWORDS)
    )
    veto = (top_is_non_leaf and top_prob >= 0.22) or (non_leaf_mass >= 0.35)
    return veto, top_label, top_prob


def validate_plant_leaf(rgb_image: np.ndarray) -> LeafValidationResult:
    """
    Execute the complete multi-stage Plant Leaf vs Non-Plant Leaf validation gate.
    Ambiguous images or non-leaf images are strictly rejected.
    """
    resized = cv2.resize(rgb_image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)

    # Stage A: Fast OpenCV structural & color analysis (~2ms)
    cv_ok, cv_reason, cv_metrics = _check_opencv_leaf_properties(rgb_image)
    if not cv_ok:
        return LeafValidationResult(
            is_valid_leaf=False,
            leaf_probability=0.0,
            non_leaf_probability=1.0,
            opencv_passed=False,
            semantic_veto_triggered=False,
            detected_imagenet_label="",
            detected_imagenet_prob=0.0,
            rejection_reason=cv_reason,
            metrics=cv_metrics,
        )

    # Stage B: Dedicated trained binary classifier (Plant Leaf vs Non-Plant Leaf)
    if not is_leaf_validator_ready():
        raise RuntimeError(
            "Binary leaf validation model not found. Run 'python train_leaf_validator.py' first."
        )
    backend, model_or_interp, lock, inp, out = _load_binary_validator_model()
    batch = np.expand_dims(resized.astype(np.float32), axis=0)
    if backend == "tflite":
        with lock:
            model_or_interp.set_tensor(inp["index"], batch)
            model_or_interp.invoke()
            leaf_prob = float(model_or_interp.get_tensor(out["index"])[0][0])
    else:
        leaf_prob = float(np.asarray(model_or_interp(batch, training=False))[0][0])
    leaf_prob = max(0.0, min(1.0, leaf_prob))
    non_leaf_prob = 1.0 - leaf_prob

    if leaf_prob < LEAF_CONFIDENCE_THRESHOLD:
        return LeafValidationResult(
            is_valid_leaf=False,
            leaf_probability=round(leaf_prob, 4),
            non_leaf_probability=round(non_leaf_prob, 4),
            opencv_passed=True,
            semantic_veto_triggered=False,
            detected_imagenet_label="",
            detected_imagenet_prob=0.0,
            rejection_reason=(
                f"Binary classifier classified image as Non-Plant Leaf "
                f"(Plant Leaf confidence {leaf_prob*100:.1f}% < {LEAF_CONFIDENCE_THRESHOLD*100:.0f}% threshold)."
            ),
            metrics=cv_metrics,
        )

    # Stage C: ImageNet-1K semantic guard (skip when binary CNN + organic hue are already near-certain)
    if leaf_prob >= 0.99 and cv_metrics["organic_hue_ratio"] >= 0.015:
        semantic_veto, inet_label, inet_prob = False, "", 0.0
    else:
        semantic_veto, inet_label, inet_prob = _check_imagenet_semantic_guard(resized)

    rejection_reason = ""
    is_valid = True
    if semantic_veto and not (leaf_prob >= 0.99 and cv_metrics["organic_hue_ratio"] >= 0.015):
        is_valid = False
        rejection_reason = (
            f"Non-leaf subject recognized ('{inet_label.replace('_', ' ')}', {inet_prob*100:.1f}%)."
        )

    return LeafValidationResult(
        is_valid_leaf=is_valid,
        leaf_probability=round(leaf_prob, 4),
        non_leaf_probability=round(non_leaf_prob, 4),
        opencv_passed=cv_ok,
        semantic_veto_triggered=semantic_veto,
        detected_imagenet_label=inet_label,
        detected_imagenet_prob=round(inet_prob, 4),
        rejection_reason=rejection_reason,
        metrics=cv_metrics,
    )


def verify_supported_plant_species(
    raw_probs: np.ndarray, class_names: List[str]
) -> Tuple[bool, str, float]:
    """
    Verify whether a validated plant leaf belongs to one of the 14 supported PlantVillage crops.
    Uses top-1 probability, aggregate species probability, and normalized softmax entropy
    so unsupported plant leaves (e.g. rose, oak, mango, fern) are rejected cleanly.
    Returns (is_supported, top_species, confidence_score).
    """
    probs = np.asarray(raw_probs, dtype=np.float64)
    prob_sum = float(np.sum(probs))
    if prob_sum > 0:
        probs = probs / prob_sum

    top_idx = int(np.argmax(probs))
    top_conf = float(probs[top_idx])
    top_species, _, _ = parse_plantvillage_label(class_names[top_idx])

    # Aggregate probability across all disease/healthy classes belonging to the same plant species
    species_prob_sum = 0.0
    for idx, cls_lbl in enumerate(class_names):
        sp, _, _ = parse_plantvillage_label(cls_lbl)
        if sp == top_species:
            species_prob_sum += float(probs[idx])

    # Normalized Shannon entropy in [0, 1]
    eps = 1e-12
    entropy = -float(np.sum(probs * np.log(probs + eps)))
    max_entropy = float(np.log(max(2, len(class_names))))
    norm_entropy = entropy / max_entropy

    is_supported = (top_conf >= SPECIES_CONFIDENCE_THRESHOLD and norm_entropy <= 0.68) or (
        species_prob_sum >= 0.50 and norm_entropy <= 0.62
    )
    return is_supported, top_species, round(top_conf, 4)
