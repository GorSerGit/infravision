"""Train the joint YOLO segmenter and the manhole state model on the pilot exports."""
import argparse
from pathlib import Path

from config import ANNOTATED_DIR, OUTPUT_DIR, PROJECT_ROOT
from data_converter import merge_yolo_datasets
from train_classifier import train_classifier
from train_segmentation import train_segmentation

CLASSES = ("wire", "transmission_tower", "manhole_cover")
MANHOLE = ANNOTATED_DIR / "manhole_pilot"
MERGED = ANNOTATED_DIR / "infrastructure_pilot"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add-poles", action="store_true")
    parser.add_argument("--device", choices=("0", "cpu"), default="0")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "infrastructure_joint")
    args = parser.parse_args()
    sources = {
        "ttpla": ANNOTATED_DIR / "ttpla_pilot",
        "manhole": MANHOLE / "segmentation",
    }
    classes = CLASSES
    merged = MERGED
    if args.add_poles:
        sources["epri"] = ANNOTATED_DIR / "epri_poles_pilot"
        classes += ("pole",)
        merged = ANNOTATED_DIR / "infrastructure_pilot_with_poles"
    if not (merged / "data.yaml").is_file():
        merge_yolo_datasets(sources, merged, classes=classes)
    segmenter = train_segmentation(
        merged / "data.yaml", PROJECT_ROOT / "models" / "yolo11n-seg.pt",
        epochs=20 if args.add_poles else 14, batch=8, imgsz=640, device=args.device, workers=2, project=args.output,
    )
    print(f"Joint segmentation checkpoint: {segmenter}", flush=True)
    if args.add_poles:
        return
    classifier = train_classifier(
        MANHOLE / "classifier", epochs=8, batch=8, size=128, device="cuda:0" if args.device == "0" else "cpu",
        project=args.output, name="manhole_classifier",
    )
    print(f"Manhole classification checkpoint: {classifier}", flush=True)


if __name__ == "__main__":
    main()
