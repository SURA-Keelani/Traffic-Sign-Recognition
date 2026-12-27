"""Shared project paths and original CNN input contract."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
LEGACY_ARCHIVE = MODELS_DIR / "legacy" / "traffic_sign_model.zip"
LEGACY_MODEL = MODELS_DIR / "legacy_classifier.keras"
TRAINED_MODEL = MODELS_DIR / "traffic_sign_classifier.keras"
DATASET = "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"
IMAGE_SIZE = 43
INPUT_SHAPE = (43, 43, 3)
NUM_CLASSES = 43
SEED = 42
BATCH_SIZE = 64
DEFAULT_THRESHOLD = 0.85
