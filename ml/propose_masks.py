"""Generate candidate infrastructure outlines for manual annotation review."""
import argparse
import json
from pathlib import Path

from PIL import ImageDraw
import torch
from ultralytics import SAM

from config import PROJECT_ROOT
from predict import load_image

MODELS = PROJECT_ROOT / "models"


class GroundedSegmenter:
    def __init__(self, device):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = device
        self.torch_device = "cuda:0" if device == "0" else "cpu"
        path = MODELS / "grounding-dino-tiny"
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            path, local_files_only=True, use_safetensors=True,
        ).to(self.torch_device).eval()
        self.segmenter = SAM(str(MODELS / "sam2.1_t.pt"))

    @torch.inference_mode()
    def predict(self, image, prompt):
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.torch_device)
        detection = self.detector(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            detection, input_ids=inputs.input_ids, threshold=0.30, text_threshold=0.25,
            target_sizes=[(image.height, image.width)],
        )[0]
        boxes = result["boxes"].tolist()
        if not boxes:
            return []
        masks = self.segmenter.predict(image, bboxes=boxes, device=self.device, verbose=False)[0].masks
        if masks is None:
            return []
        return [
            {"label": label, "confidence": score, "box_xyxy": box, "mask_polygon_xy": contour.tolist()}
            for label, score, box, contour in zip(
                result["text_labels"], result["scores"].tolist(), boxes, masks.xy, strict=True
            )
        ]


def save(source, output, image, objects):
    output.mkdir(parents=True)
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    for item in objects:
        polygon = [tuple(point) for point in item["mask_polygon_xy"]]
        if len(polygon) >= 3:
            draw.polygon(polygon, outline=(255, 60, 50), width=3)
        draw.text(tuple(item["box_xyxy"][:2]), item["label"], fill=(255, 60, 50))
    preview.save(output / "preview.jpg")
    (output / "proposals.json").write_text(
        json.dumps({"source": str(source.resolve()), "annotation_status": "unverified",
                    "objects": objects}, indent=2, allow_nan=False), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Image or directory of images")
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompt", default="utility pole. overhead cable. manhole cover. outdoor electrical cabinet.")
    parser.add_argument("--device", choices=("cpu", "0"), default="0")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    sources = sorted(
        path for path in args.source.iterdir()
        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png")
    ) if args.source.is_dir() else [args.source]
    if not sources or not all(path.is_file() for path in sources):
        parser.error(f"No input images found at {args.source}")
    model = GroundedSegmenter(args.device)
    for source in sources[:args.limit]:
        image = load_image(source)
        objects = model.predict(image, args.prompt)
        output = args.output / source.name if args.source.is_dir() else args.output
        save(source, output, image, objects)
        print(f"{source.name}: {len(objects)} candidate masks", flush=True)


if __name__ == "__main__":
    main()
