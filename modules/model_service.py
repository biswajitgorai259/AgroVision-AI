"""
Real TensorFlow/Keras CNN model loader and inference engine for PlantVillage classification.
Never fabricates predictions, accuracies, or metrics.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import streamlit as st

from config import CLASS_INDICES_PATH, IMAGE_SIZE, MODEL_PATH, MODEL_TFLITE_PATH, TRAINING_METRICS_PATH
from modules.disease_catalog import parse_plantvillage_label
from modules.leaf_validator import verify_supported_plant_species


@dataclass
class PredictionResult:
    """Real CNN classification output for a single leaf image."""

    predicted_class: str
    plant_species: str
    disease_name: str
    is_healthy: bool
    confidence: float
    top_3: List[Dict[str, Any]]
    inference_ms: float
    model_architecture: str
    is_supported_species: bool = True
    species_confidence: float = 0.0


def is_model_ready() -> bool:
    """Return True if a trained CNN model (TFLite or Keras) and class index mapping exist."""
    return (MODEL_TFLITE_PATH.exists() or MODEL_PATH.exists()) and CLASS_INDICES_PATH.exists()


@st.cache_data(show_spinner=False)
def load_training_metrics() -> Optional[Dict[str, Any]]:
    """Load real training & validation metrics produced during train.py execution."""
    if not TRAINING_METRICS_PATH.exists():
        return None
    try:
        with open(TRAINING_METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_class_names() -> List[str]:
    """Load ordered class labels matching the CNN softmax output layer."""
    if not CLASS_INDICES_PATH.exists():
        return []
    with open(CLASS_INDICES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        # Support {"0": "ClassName"} or {"ClassName": 0}
        sample_key = next(iter(data.keys()), "")
        if sample_key.isdigit():
            return [data[str(i)] for i in range(len(data))]
        return [k for k, _ in sorted(data.items(), key=lambda kv: kv[1])]
    return []


@st.cache_resource(show_spinner=False)
def _load_keras_model():
    """Load and cache the PlantVillage CNN model (lightweight LiteRT/TFLite first, Keras fallback)."""
    if MODEL_TFLITE_PATH.exists():
        try:
            try:
                from ai_edge_litert.interpreter import Interpreter

                interp = Interpreter(model_path=str(MODEL_TFLITE_PATH), num_threads=2)
            except ImportError:
                import os

                os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
                os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
                import tensorflow as tf

                interp = tf.lite.Interpreter(model_path=str(MODEL_TFLITE_PATH), num_threads=2)
            interp.allocate_tensors()
            return ("tflite", interp, threading.Lock(), interp.get_input_details()[0], interp.get_output_details()[0])
        except Exception:
            pass

    import os

    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained CNN model not found at {MODEL_TFLITE_PATH} or {MODEL_PATH}. Run 'python train.py' first."
        )
    model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
    return ("keras", model, None, None, None)


def clear_model_cache() -> None:
    """Clear cached model (useful after retraining)."""
    _load_keras_model.clear()


def predict_leaf_disease(rgb_image: np.ndarray) -> PredictionResult:
    """
    Run real CNN forward-pass inference on a validated RGB leaf image.
    Uses exact preprocessing expected by the trained model (MobileNetV2 [-1, 1] or Rescaling).
    """
    if not is_model_ready():
        raise RuntimeError(
            "No trained CNN model found. Please train the model using "
            "'python train.py' on the PlantVillage dataset before running predictions."
        )

    class_names = load_class_names()
    if not class_names:
        raise RuntimeError("Class label index file is empty or corrupted.")

    backend, model_or_interp, lock, inp, out = _load_keras_model()

    # Resize to model input dimensions (224x224 RGB)
    resized = cv2.resize(rgb_image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    img_array = resized.astype(np.float32)

    # Check if model contains its own Rescaling layer; otherwise apply MobileNetV2 preprocessing
    metrics = load_training_metrics() or {}
    preprocessing_mode = metrics.get("preprocessing", "internal_rescaling")
    if preprocessing_mode == "mobilenet_v2":
        # MobileNetV2 expects [-1, 1]
        img_array = (img_array / 127.5) - 1.0
    elif preprocessing_mode == "rescale_0_1":
        img_array = img_array / 255.0
    # If "internal_rescaling", pass [0, 255] float32 directly into model layers

    batch = np.expand_dims(img_array, axis=0)

    t0 = time.perf_counter()
    if backend == "tflite":
        with lock:
            model_or_interp.set_tensor(inp["index"], batch)
            model_or_interp.invoke()
            probs = np.asarray(model_or_interp.get_tensor(out["index"])[0], dtype=np.float64)
    else:
        probs = np.asarray(model_or_interp(batch, training=False), dtype=np.float64)[0]
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if probs.ndim != 1 or len(probs) != len(class_names):
        raise RuntimeError(
            f"Model output shape mismatch: expected {len(class_names)} classes, got {probs.shape}."
        )

    # Ensure numerical normalization
    prob_sum = float(np.sum(probs))
    if prob_sum > 0:
        probs = probs / prob_sum

    sorted_indices = np.argsort(probs)[::-1]
    top_idx = int(sorted_indices[0])
    top_label = class_names[top_idx]
    top_conf = float(probs[top_idx])

    plant_species, disease_name, is_healthy = parse_plantvillage_label(top_label)

    top_3: List[Dict[str, Any]] = []
    for idx in sorted_indices[:3]:
        lbl = class_names[int(idx)]
        p_name, d_name, healthy_flag = parse_plantvillage_label(lbl)
        top_3.append(
            {
                "raw_class": lbl,
                "plant": p_name,
                "disease": d_name,
                "is_healthy": healthy_flag,
                "confidence": round(float(probs[int(idx)]), 6),
            }
        )

    is_supported, _, sp_conf = verify_supported_plant_species(probs, class_names)

    return PredictionResult(
        predicted_class=top_label,
        plant_species=plant_species,
        disease_name=disease_name,
        is_healthy=is_healthy,
        confidence=top_conf,
        top_3=top_3,
        inference_ms=inference_ms,
        model_architecture=str(metrics.get("architecture", "MobileNetV2-CNN")),
        is_supported_species=is_supported,
        species_confidence=sp_conf,
    )
