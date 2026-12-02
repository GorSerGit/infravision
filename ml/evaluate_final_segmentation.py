"""Compare segmentation checkpoints on the exact same held-out images."""
import argparse
import json
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = []
    for weights in args.weights:
        model = YOLO(str(weights))
        metrics = model.val(data=str(args.data.resolve()), split="test", imgsz=640,
                            batch=8, workers=0, device=args.device, plots=False,
                            project=str(args.output.resolve().parent / "validation_runs"))
        report.append({
            "weights": str(weights.resolve()),
            "images": metrics.speed and int(model.validator.seen) if getattr(model, "validator", None) else None,
            "mask_map50": float(metrics.seg.map50),
            "mask_map50_95": float(metrics.seg.map),
            "box_map50": float(metrics.box.map50),
            "classes": {metrics.names[int(i)]: {"mask_map50": float(metrics.seg.ap50[j]),
                                                "mask_map50_95": float(metrics.seg.ap[j])}
                        for j, i in enumerate(metrics.seg.ap_class_index)},
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
