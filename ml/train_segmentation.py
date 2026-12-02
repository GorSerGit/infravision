"""Train and evaluate the infrastructure segmenter."""
from pathlib import Path

from config import OUTPUT_DIR


def train_segmentation(data, model="yolo11n-seg.pt", *, epochs=100, batch=8, imgsz=640,
               device=None, workers=0, project=OUTPUT_DIR, name="segmentation"):
    from ultralytics import YOLO

    data = Path(data).resolve()
    if not data.is_file():
        raise ValueError(f"YOLO dataset YAML not found: {data}")
    detector = YOLO(str(model))
    if detector.task != "segment":
        raise ValueError("Expected a segmentation model such as yolo11n-seg.pt.")
    detector.train(data=str(data), epochs=epochs, batch=batch, imgsz=imgsz,
                   device=device, workers=workers, project=str(Path(project).resolve()),
                   name=name, exist_ok=False, seed=42, plots=False)
    best = Path(detector.trainer.best)
    if not best.is_file():
        raise RuntimeError("Training produced no best checkpoint.")
    return best
