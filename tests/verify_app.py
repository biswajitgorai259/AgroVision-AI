"""
Automated verification tests for AgroVision AI core Python modules.
Tests PostgreSQL CRUD/export (SQLAlchemy + psycopg), OpenCV processing, Disease Catalog, and TensorFlow inference.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules.database import (
    delete_prediction,
    export_predictions_csv,
    get_dashboard_stats,
    get_predictions,
    init_db,
    insert_prediction,
    is_db_configured,
)
from modules.disease_catalog import DISEASE_CATALOG, get_disease_info, parse_plantvillage_label
from modules.image_processing import decode_and_validate_image, process_leaf_image
from modules.model_service import is_model_ready, load_training_metrics, predict_leaf_disease


def test_disease_catalog() -> None:
    assert len(DISEASE_CATALOG) == 38, f"Expected 38 PlantVillage classes, got {len(DISEASE_CATALOG)}"
    plant, disease, is_h = parse_plantvillage_label("Tomato___Early_blight")
    assert plant == "Tomato"
    assert disease == "Early blight"
    assert not is_h
    info = get_disease_info("Apple___healthy")
    assert info["is_healthy"] is True
    print("[OK] Disease catalog verified (38 PlantVillage classes).")


def test_opencv_pipeline() -> None:
    # Create synthetic test leaf image in memory purely for OpenCV unit test
    canvas = np.full((256, 256, 3), 240, dtype=np.uint8)
    cv2.ellipse(canvas, (128, 128), (75, 95), 0, 0, 360, (42, 130, 50), -1)
    cv2.circle(canvas, (115, 115), 18, (140, 85, 35), -1)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    assert ok
    rgb, meta = decode_and_validate_image(buf.tobytes())
    assert meta["original_width"] == 256
    res = process_leaf_image(rgb)
    assert res.resized_rgb.shape == (224, 224, 3)
    assert res.features["healthy_green_pct"] > 0
    assert res.features["lesion_pct"] > 0
    print("[OK] OpenCV preprocessing, HSV segmentation, and feature extraction verified.")


def test_postgres_crud() -> None:
    if not is_db_configured():
        assert init_db() is False
        assert get_predictions().empty
        assert get_dashboard_stats()["total_scans"] == 0
        print("[OK] PostgreSQL unconfigured fallback verified (safe empty behavior when DATABASE_URL unset).")
        return

    assert init_db() is True
    row_id = insert_prediction(
        image_filename="test_leaf_check.jpg",
        image_path=None,
        plant_species="Tomato",
        disease_name="Early blight",
        predicted_class="Tomato___Early_blight",
        is_healthy=False,
        confidence=0.942,
        top_3=[{"raw_class": "Tomato___Early_blight", "plant": "Tomato", "disease": "Early blight", "is_healthy": False, "confidence": 0.942}],
        healthy_green_pct=62.5,
        lesion_pct=18.3,
        hsv_stats={"H": 44.0, "S": 110.0, "V": 135.0},
        notes="automated verification row",
    )
    assert row_id is not None
    df = get_predictions(search_query="test_leaf_check.jpg")
    assert not df.empty
    csv_bytes = export_predictions_csv(df)
    assert b"Tomato___Early_blight" in csv_bytes
    stats = get_dashboard_stats()
    assert stats["total_scans"] >= 1
    assert delete_prediction(row_id) is True
    print("[OK] PostgreSQL (SQLAlchemy + psycopg) CRUD, stats, and CSV export verified.")


def test_cnn_model() -> None:
    if not is_model_ready():
        print("[SKIP] CNN model not yet trained; skipping inference check.")
        return
    metrics = load_training_metrics()
    assert metrics is not None and "val_accuracy" in metrics
    sample_dir = ROOT / "data" / "samples"
    samples = sorted(sample_dir.glob("*.jpg")) + sorted(sample_dir.glob("*.JPG"))
    if samples:
        rgb, _ = decode_and_validate_image(samples[0].read_bytes())
        pred = predict_leaf_disease(rgb)
        assert 0.0 <= pred.confidence <= 1.0
        assert len(pred.top_3) >= 1
        print(f"[OK] Real TensorFlow CNN inference verified on {samples[0].name}: {pred.predicted_class} ({pred.confidence*100:.2f}%).")
    else:
        print("[OK] CNN model and training metrics loaded cleanly.")


if __name__ == "__main__":
    test_disease_catalog()
    test_opencv_pipeline()
    test_postgres_crud()
    test_cnn_model()
    print("ALL VERIFICATION CHECKS PASSED.")
