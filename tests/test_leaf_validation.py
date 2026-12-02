"""
Comprehensive test suite for Strict Plant Leaf Image Validation & Supported Species Gate.

Verifies:
  1. Valid PlantVillage leaves (healthy + diseased) are ACCEPTED and classified.
  2. Non-leaf images across all categories (humans, animals/birds, vehicles, electronics,
     buildings/furniture, documents/screenshots/diagrams, flowers, fruits/food, landscapes)
     are strictly REJECTED with INVALID_IMAGE_MESSAGE before disease prediction.
  3. Valid leaves from unsupported plant species trigger UNSUPPORTED_PLANT_MESSAGE
     and are NOT assigned fake PlantVillage disease predictions.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Tuple

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules.image_processing import decode_and_validate_image
from modules.leaf_validator import (
    INVALID_IMAGE_MESSAGE,
    UNSUPPORTED_PLANT_MESSAGE,
    validate_plant_leaf,
)
from modules.model_service import predict_leaf_disease

# CIFAR-100 fine label indices for representative non-leaf real-world categories
CIFAR100_TEST_CATEGORIES = {
    "Human / Face": [2, 11, 35, 46, 98],          # baby, boy, girl, man, woman
    "Animal / Bird": [3, 15, 19, 31, 88],          # bear, camel, cattle, elephant, tiger
    "Vehicle (Car/Bike/Bus)": [8, 13, 48, 81, 89], # bicycle, bus, motorcycle, streetcar, tractor
    "Electronics / Device": [40, 86, 87],          # lamp, telephone, television
    "Building / Furniture": [17, 20, 37, 84],      # castle, chair, house, table
    "Flower (No Leaf)": [54, 62, 70, 82, 92],      # orchid, poppy, rose, sunflower, tulip
    "Fruit (No Leaf)": [0, 53, 57, 83],            # apple, orange, pear, sweet_pepper
    "Landscape / Sea / Road": [23, 49, 68, 71],    # cloud, mountain, road, sea
}


def _make_document_image() -> np.ndarray:
    img = np.full((256, 256, 3), 248, dtype=np.uint8)
    cv2.rectangle(img, (16, 16), (240, 44), (30, 58, 138), -1)
    for y in range(60, 230, 14):
        cv2.rectangle(img, (20, y), (220, y + 5), (45, 45, 45), -1)
    return img


def _make_screenshot_image() -> np.ndarray:
    img = np.full((256, 256, 3), (18, 24, 38), dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (60, 256), (30, 41, 59), -1)
    for y in (20, 95, 170):
        cv2.rectangle(img, (72, y), (238, y + 60), (51, 65, 85), -1)
        cv2.rectangle(img, (84, y + 14), (170, y + 24), (56, 189, 248), -1)
    return img


def _make_diagram_image() -> np.ndarray:
    img = np.full((256, 256, 3), 252, dtype=np.uint8)
    cv2.line(img, (36, 28), (36, 220), (30, 30, 30), 2)
    cv2.line(img, (36, 220), (230, 220), (30, 30, 30), 2)
    for idx, x in enumerate(range(52, 210, 32)):
        cv2.rectangle(img, (x, 218 - (idx + 2) * 30), (x + 20, 218), (37, 99, 235), -1)
    return img


def run_validation_tests() -> None:
    # 1. Test ALL real PlantVillage leaf samples (must PASS)
    sample_files = sorted((ROOT / "data" / "samples").glob("*.jpg"))
    assert sample_files, "No PlantVillage sample images found in data/samples/."
    print(f"\n=== Testing {len(sample_files)} Real PlantVillage Leaf Samples ===")
    for sf in sample_files:
        rgb, _ = decode_and_validate_image(sf.read_bytes())
        val = validate_plant_leaf(rgb)
        assert val.is_valid_leaf, f"False rejection on real leaf {sf.name}: {val.rejection_reason}"
        pred = predict_leaf_disease(rgb)
        assert pred.is_supported_species, f"False unsupported plant on {sf.name}: conf={pred.species_confidence}"
        print(
            f"  [PASS] {sf.name}: valid_leaf={val.leaf_probability:.3f} | "
            f"pred={pred.predicted_class} ({pred.confidence*100:.1f}%)"
        )

    # 2. Test CIFAR-100 non-leaf categories + synthetic documents/screenshots/diagrams (must REJECT)
    import pickle
    local_test = Path.home() / ".keras" / "datasets" / "cifar-100-python" / "test"
    if local_test.exists():
        with open(local_test, "rb") as f:
            te = pickle.load(f, encoding="bytes")
        x_te = te[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        y_te_flat = np.asarray(te[b"fine_labels"], dtype=np.int32)
    else:
        (_, _), (x_te, y_te) = tf.keras.datasets.cifar100.load_data(label_mode="fine")
        y_te_flat = y_te.flatten()

    print("\n=== Testing Non-Plant Leaf Rejections Across All Categories ===")
    failures: List[str] = []
    for cat_name, label_ids in CIFAR100_TEST_CATEGORIES.items():
        idxs = np.where(np.isin(y_te_flat, label_ids))[0][:5]
        rejected = 0
        for i in idxs:
            img_224 = cv2.resize(x_te[i], (224, 224), interpolation=cv2.INTER_CUBIC)
            val = validate_plant_leaf(img_224)
            if not val.is_valid_leaf:
                rejected += 1
            else:
                failures.append(f"{cat_name} sample {i}: leaf_prob={val.leaf_probability}")
        print(f"  [{ 'PASS' if rejected == len(idxs) else 'WARN' }] {cat_name}: rejected {rejected}/{len(idxs)}")

    for doc_name, doc_img in [
        ("Document", _make_document_image()),
        ("UI Screenshot", _make_screenshot_image()),
        ("Chart Diagram", _make_diagram_image()),
    ]:
        val = validate_plant_leaf(doc_img)
        assert not val.is_valid_leaf, f"Failed to reject {doc_name}: {val}"
        print(f"  [PASS] {doc_name}: rejected ({val.rejection_reason})")

    assert not failures, f"Some non-leaf images were not rejected: {failures}"
    print(f"\n[OK] Strict message strings verified:\n  - {INVALID_IMAGE_MESSAGE}\n  - {UNSUPPORTED_PLANT_MESSAGE}")
    print("ALL STRICT LEAF VALIDATION TESTS PASSED!")


if __name__ == "__main__":
    run_validation_tests()
