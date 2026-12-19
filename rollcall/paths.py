import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"
DEMO_DIR = ASSETS_DIR / "demo"

PRETRAINED_PATH = MODELS_DIR / "facenet_20170512-110547_weights.h5"
# Weights the app uses; set ROLLCALL_WEIGHTS to use a fine-tuned file (scripts/finetune_triplet.py) instead.
FACENET_PATH = Path(os.environ.get("ROLLCALL_WEIGHTS", PRETRAINED_PATH))
FACENET_URL = "https://github.com/faustomorales/keras-facenet/releases/download/v0.3.1/20170512-110547-weights.h5"
FACENET_SHA256 = "668e950140ad76f1e21e3a2bc1d3ad9c673734ea8ea1abbf4ecc44d1dbdd400b"

YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"

CALIBRATION_PATH = MODELS_DIR / "calibration.json"
