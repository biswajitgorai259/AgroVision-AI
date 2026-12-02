"""
Central configuration for AgroVision AI — Smart Agriculture Plant Disease Detection.
Loads environment variables securely using python-dotenv.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Suppress TensorFlow oneDNN info logs & verbose C++ runtime notices cleanly
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("OMP_NUM_THREADS", "2")

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent

# Load .env file securely once at startup
_ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=False)

# Repository asset paths (reliable relative paths inside project root)
DATA_DIR = BASE_DIR / "data"
DATASET_DIR = DATA_DIR / "plantvillage"
SAMPLE_IMAGES_DIR = DATA_DIR / "samples"
MODELS_DIR = BASE_DIR / "models"

# Runtime writable storage (uses Render persistent disk when mounted, falls back cleanly to ./data)
_persistent_root = os.getenv("AGROVISION_DATA_DIR", "").strip() or os.getenv("RENDER_DISK_PATH", "").strip()
RUNTIME_DATA_DIR = Path(_persistent_root) if _persistent_root else DATA_DIR
try:
    RUNTIME_DATA_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    RUNTIME_DATA_DIR = DATA_DIR
    RUNTIME_DATA_DIR.mkdir(parents=True, exist_ok=True)

UPLOADS_DIR = RUNTIME_DATA_DIR / "uploads"

MODEL_PATH = MODELS_DIR / "plant_disease_model.keras"
MODEL_TFLITE_PATH = MODELS_DIR / "plant_disease_model.tflite"
CLASS_INDICES_PATH = MODELS_DIR / "class_indices.json"
TRAINING_METRICS_PATH = MODELS_DIR / "training_metrics.json"
LEAF_VALIDATOR_MODEL_PATH = MODELS_DIR / "leaf_validator_model.keras"
LEAF_VALIDATOR_TFLITE_PATH = MODELS_DIR / "leaf_validator_model.tflite"
LEAF_VALIDATOR_METRICS_PATH = MODELS_DIR / "leaf_validator_metrics.json"
IMAGENET_GUARD_TFLITE_PATH = MODELS_DIR / "imagenet_guard.tflite"
IMAGENET_CLASS_INDEX_PATH = MODELS_DIR / "imagenet_class_index.json"


def get_database_url() -> str:
    """
    Read DATABASE_URL securely from environment/.env and normalize it for SQLAlchemy + psycopg3.
    Supports Render PostgreSQL and Neon PostgreSQL URLs starting with postgres:// or postgresql://.
    """
    raw = os.getenv("DATABASE_URL", "").strip()
    if not raw and _ENV_PATH.exists():
        load_dotenv(dotenv_path=_ENV_PATH, override=False)
        raw = os.getenv("DATABASE_URL", "").strip()
    if not raw or raw in ("YOUR_DATABASE_URL", "MY_DATABASE_URL"):
        return ""
    if raw.startswith("postgres://"):
        normalized = "postgresql+psycopg://" + raw[len("postgres://") :]
    elif raw.startswith("postgresql://") and "+psycopg" not in raw.split("://", 1)[0]:
        normalized = "postgresql+psycopg://" + raw[len("postgresql://") :]
    else:
        normalized = raw

    if ".render.com" in normalized and "sslmode=" not in normalized:
        sep = "&" if "?" in normalized else "?"
        normalized = f"{normalized}{sep}sslmode=require"
    return normalized


# Ensure required runtime directories exist
for _dir in (DATA_DIR, RUNTIME_DATA_DIR, UPLOADS_DIR, SAMPLE_IMAGES_DIR, MODELS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Model & Image Processing Parameters
IMAGE_SIZE = (224, 224)
MAX_UPLOAD_MB = 15
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp"}
LEAF_CONFIDENCE_THRESHOLD = 0.72
SPECIES_CONFIDENCE_THRESHOLD = 0.28

SUPPORTED_PLANT_SPECIES = [
    "Apple",
    "Blueberry",
    "Cherry (including sour)",
    "Corn (Maize)",
    "Grape",
    "Orange",
    "Peach",
    "Pepper (Bell)",
    "Potato",
    "Raspberry",
    "Soybean",
    "Squash",
    "Strawberry",
    "Tomato",
]

# AI API Configuration (read strictly from environment; sanitize model ID)
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
_DEPRECATED_MODEL_PREFIXES = ("gemini-1.", "gemini-2.0", "gemini-pro")


def get_gemini_model() -> str:
    """Return a valid active Gemini model ID, falling back safely if env contains a token or deprecated ID."""
    raw = os.getenv("GEMINI_MODEL", "").strip()
    if (
        not raw
        or not raw.lower().startswith("gemini-")
        or any(raw.lower().startswith(bad) for bad in _DEPRECATED_MODEL_PREFIXES)
    ):
        return DEFAULT_GEMINI_MODEL
    return raw


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = get_gemini_model()

# Application Metadata
APP_NAME = "AgroVision AI"
APP_TAGLINE = "Smart Agriculture — Plant Disease Detection & Leaf Analytics"
APP_VERSION = "1.0.0"
