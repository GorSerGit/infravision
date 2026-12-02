"""Evaluate the saved infrastructure models on their held-out pilot splits."""
import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from ultralytics import YOLO

from config import ANNOTATED_DIR, OUTPUT_DIR
from train_classifier import Classifier, Crops, run_epoch


def classify_test(checkpoint, root, device):
    device = torch.device("cuda:0" if device == "0" else "cpu")
    classifier = Classifier(checkpoint, device)
    with (root / "test.csv").open(encoding="utf8", newline="") as stream:
        rows = [(root / row["image"], row["severity"], "", None) for row in csv.DictReader(stream)]
    crops = Crops(rows, classifier.classes, 128, False)
    crops.transform = classifier.transform
    results = run_epoch(classifier.model, DataLoader(crops, batch_size=16), device)
    return {"images": len(rows), **results["severity"]}


def evaluate(segmenter, dataset, classifier_path, pole_classifier, output, device):
    segmenter = YOLO(str(segmenter))
    report = segmenter.val(
        data=str(dataset.resolve()), split="test", imgsz=640, batch=8, workers=0,
        device=device, plots=False, verbose=False, project=str(output.parent / "validation"),
    )
    class_metrics = {}
    for rank, category in enumerate(report.seg.ap_class_index):
        box_p, box_r, box_map50, box_map, mask_p, mask_r, mask_map50, mask_map = report.class_result(rank)
        class_metrics[segmenter.names[int(category)]] = {
            "box_map50": box_map50, "box_map50_95": box_map,
            "mask_map50": mask_map50, "mask_map50_95": mask_map,
            "mask_precision": mask_p, "mask_recall": mask_r,
        }
    metrics = {"segmentation_test": {"mask_map50": report.seg.map50,
                                    "mask_map50_95": report.seg.map, "classes": class_metrics}}
    if classifier_path:
        metrics["manhole_classifier_test"] = classify_test(
            classifier_path, ANNOTATED_DIR / "manhole_pilot" / "classifier", device)
    if pole_classifier:
        metrics["pole_lean_classifier_test"] = classify_test(
            pole_classifier, ANNOTATED_DIR / "pole_lean_pilot", device)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(metrics, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seg-weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--clf-weights", type=Path)
    parser.add_argument("--pole-clf-weights", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "infrastructure_joint" / "test_metrics.json")
    parser.add_argument("--device", choices=("0", "cpu"), default="0")
    args = parser.parse_args()
    evaluate(args.seg_weights, args.data, args.clf_weights, args.pole_clf_weights, args.output, args.device)


if __name__ == "__main__":
    main()
