"""Segment a photo and classify each detected object crop."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps
import torch
from ultralytics import YOLO
from ultralytics.utils.ops import scale_masks

from mask_crop import masked_crop
from train_classifier import Classifier


def load_image(source):
    with Image.open(source) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


def load_classifier(weights, device):
    classifier_device = "cuda:0" if device == "0" else device
    return Classifier(weights, classifier_device or ("cuda:0" if torch.cuda.is_available() else "cpu"))


def classify_image(source, weights, *, device=None, top_k=1):
    image = load_image(source)
    print(json.dumps(load_classifier(weights, device)(image, top_k=top_k), ensure_ascii=False, indent=2))


def predict_image(source, seg_weights, clf_weights, output, *, device=None, conf=0.25, case_weights=None, top_k=1):
    for path in (source, seg_weights, clf_weights):
        if path is not None and not path.is_file():
            raise ValueError(f"File not found: {path}")
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"Prediction output exists: {output}. Choose a new --output.")
    segmenter = YOLO(str(seg_weights.resolve()))
    if segmenter.task != "segment":
        raise ValueError("--seg-weights must point to YOLO segmentation weights.")
    case_weights = case_weights or {}
    unknown = set(case_weights) - set(segmenter.names.values())
    if unknown:
        raise ValueError(f"Unknown segmentation classes for routing: {sorted(unknown)}")
    for path in case_weights.values():
        if not path.is_file():
            raise ValueError(f"Classifier weights not found: {path}")
    classifiers = {}
    classifier = load_classifier(clf_weights, device) if clf_weights is not None else None
    image = load_image(source)
    result = segmenter.predict(image, device=device, conf=conf, verbose=False)[0]
    objects = []
    if result.masks is not None:
        boxes = result.boxes.cpu()
        detections = zip(
            boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist(), result.masks.xy, strict=True
        )
        for index, (xyxy, category, score, polygon) in enumerate(detections):
            x1, y1, x2, y2 = xyxy
            bounds = (
                max(0, math.floor(x1)), max(0, math.floor(y1)),
                min(image.width, math.ceil(x2)), min(image.height, math.ceil(y2)),
            )
            if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
                continue
            name = result.names[int(category)]
            selected = classifier
            if name in case_weights:
                if name not in classifiers:
                    classifiers[name] = load_classifier(case_weights[name], device)
                selected = classifiers[name]
            classification = {}
            if selected is not None:
                crop = image.crop(bounds)
                if selected.masked:
                    mask = result.masks.data[index:index + 1, None].float()
                    mask = scale_masks(mask, (image.height, image.width))[0, 0]
                    mask = Image.fromarray((mask > 0.5).byte().mul(255).cpu().numpy())
                    if mask.getbbox() is not None:
                        crop = masked_crop(image, mask)
                    else:
                        crop = None
                if crop is not None:
                    classification["classification"] = selected(crop, top_k=top_k)
                else:
                    classification["classification_status"] = "empty_mask"
            objects.append({
                "class": name, "confidence": score,
                "box_xyxy": list(bounds), "mask_polygon_xy": polygon.tolist(),
                **classification,
            })
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        Image.fromarray(result.plot()[..., ::-1]).save(stage / "preview.jpg")
        (stage / "objects.json").write_text(
            json.dumps({"image": str(source.resolve()), "objects": objects},
                       ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        stage.rename(output)
    print(f"Objects: {len(objects)}. Results: {output}")
