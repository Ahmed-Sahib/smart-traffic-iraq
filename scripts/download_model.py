"""Download the official pretrained YOLOv8 nano checkpoint; no training."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from traffic_ai.detection import download_model

if __name__ == "__main__":
    try:
        print(f"Pretrained model ready: {download_model()}")
    except Exception as exc:
        print(f"Model download failed: {exc}", file=sys.stderr)
        sys.exit(1)
