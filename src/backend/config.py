import os
from pathlib import Path

# Custom minimal dotenv parser to avoid adding new dependencies
def load_dotenv(env_path=".env"):
    if not os.path.exists(env_path):
        # try one level up if run from subdirs
        env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), ".env")
        if not os.path.exists(env_path):
            return
            
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip("'\"")
                os.environ[key] = value

load_dotenv()

# Data Phase
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
TIF_DIR = Path(os.getenv("TIF_DIR", "data/images"))
JPG_DIR = Path(os.getenv("JPG_DIR", "data/images_jpg"))
LABELS_DIR = Path(os.getenv("LABELS_DIR", "data/labels"))
DATASET_DIR = Path(os.getenv("DATASET_DIR", "dataset"))

_class_names_str = os.getenv("CLASS_NAMES", "Dry Cargo Ship,Liquid Cargo Ship,Passenger Ship,Cargo Truck,Small Car,Dump Truck,Van,Excavator")
CLASS_NAMES = [c.strip() for c in _class_names_str.split(",")]
NUM_CLASSES = int(os.getenv("NUM_CLASSES", str(len(CLASS_NAMES))))
BATCH_SIZE_DATASET_TEST = int(os.getenv("BATCH_SIZE_DATASET_TEST", "2"))

TRAIN_FILES = [f.strip() for f in os.getenv("TRAIN_FILES", "0,1").split(",")]
VAL_FILES = [f.strip() for f in os.getenv("VAL_FILES", "10").split(",")]
TEST_FILES = [f.strip() for f in os.getenv("TEST_FILES", "100").split(",")]

# Training Phase
CHECKPOINTS_DIR = os.getenv("CHECKPOINTS_DIR", "checkpoints")
EPOCHS = int(os.getenv("EPOCHS", "5"))
TRAIN_BATCH_SIZE = int(os.getenv("TRAIN_BATCH_SIZE", "2"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "1e-4"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "1e-4"))

# Evaluation & Inference
CHECKPOINT_PATH = os.getenv("CHECKPOINT_PATH", "checkpoints/best_model.pth")
DATASET_REPORT_DIR = os.getenv("DATASET_REPORT_DIR", "dataset_report")
TEST_REPORT_PATH = os.getenv("TEST_REPORT_PATH", "dataset_report/test_report.md")
TEST_BATCH_SIZE = int(os.getenv("TEST_BATCH_SIZE", "1"))
INFERENCE_IMG_DIR = os.getenv("INFERENCE_IMG_DIR", "data/images_jpg")
PREDICTIONS_IMG_DIR = os.getenv("PREDICTIONS_IMG_DIR", "predictions/images")
PREDICTIONS_JSON_DIR = os.getenv("PREDICTIONS_JSON_DIR", "predictions/json")
PREDICTIONS_CSV_DIR = os.getenv("PREDICTIONS_CSV_DIR", "predictions/csv")
PREDICTIONS_CSV_PATH = os.getenv("PREDICTIONS_CSV_PATH", "predictions/csv/predictions.csv")
