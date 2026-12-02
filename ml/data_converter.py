"""Merge conventional YOLO exports, preserving their original splits."""
import hashlib
import math
import re
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from config import MGTC_CLASSES

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ALIASES = {
    "utility_pole": "pole", "telephone_pole": "pole", "power_pole": "pole",
    "control_box": "distribution_box", "conductor": "wire",
}


def read_names(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    names = data.get("names") if isinstance(data, dict) else None
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not names:
        raise ValueError(f"Missing class names in {path}")
    result = {int(index): str(name) for index, name in names.items()}
    if set(result) != set(range(len(result))) or len(set(result.values())) != len(result):
        raise ValueError(f"Expected unique names and contiguous class IDs in {path}")
    return result


def split_folders(root, split):
    aliases = ("val", "valid") if split == "val" else (split,)
    folders = []
    for alias in aliases:
        candidates = (
            (root / alias / "images", root / alias / "labels"),
            (root / "images" / alias, root / "labels" / alias),
        )
        folders.extend((images, labels) for images, labels in candidates if images.is_dir())
    return folders


def remap_polygons(label, mapping):
    if not label.is_file():
        raise ValueError(f"Missing label file: {label}. Use an empty .txt for background.")
    polygons = []
    had_polygons = False
    for number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        had_polygons = True
        try:
            category, *coordinates = line.split()
            target = mapping[int(category)]
            points = list(map(float, coordinates))
            if len(points) < 6 or len(points) % 2:
                raise ValueError
            if not all(math.isfinite(value) and 0 <= value <= 1 for value in points):
                raise ValueError
            vertices = list(zip(points[::2], points[1::2]))
            area2 = sum(
                x1 * y2 - x2 * y1
                for (x1, y1), (x2, y2) in zip(vertices, vertices[1:] + vertices[:1])
            )
            if abs(area2) <= 1e-10:
                raise ValueError
        except (ValueError, KeyError) as exc:
            raise ValueError(f"Invalid YOLO segmentation polygon: {label}:{number}") from exc
        if target is not None:
            polygons.append(f"{target} {' '.join(coordinates)}")
    return polygons, had_polygons


def merge_yolo_datasets(datasets: dict[str, Path], output_dir: Path, classes=MGTC_CLASSES):
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError(f"Output exists: {output_dir}. Choose a new --merged directory.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    positives = Counter()
    seen = {}
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        stage = Path(temporary) / "dataset"
        for root in datasets.values():
            root = root.resolve()
            mapping = {}
            for index, name in read_names(root / "data.yaml").items():
                normalized = re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")
                canonical = name if name in classes else ALIASES.get(normalized, normalized)
                mapping[index] = classes.index(canonical) if canonical in classes else None
            for split in ("train", "val", "test"):
                for images, labels in split_folders(root, split):
                    for image in sorted(images.rglob("*")):
                        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
                            continue
                        label = (labels / image.relative_to(images)).with_suffix(".txt")
                        polygons, had_polygons = remap_polygons(label, mapping)
                        if had_polygons and not polygons:
                            continue
                        digest = hashlib.sha256(image.read_bytes()).hexdigest()
                        previous = seen.get(digest)
                        record = (split, sorted(polygons))
                        if previous is not None:
                            if previous != record:
                                raise ValueError(f"Duplicate image across splits or inconsistent labels: {image}")
                            continue
                        seen[digest] = record
                        image_dir = stage / "images" / split
                        label_dir = stage / "labels" / split
                        image_dir.mkdir(parents=True, exist_ok=True)
                        label_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(image, image_dir / f"{digest}{image.suffix.lower()}")
                        (label_dir / f"{digest}.txt").write_text(
                            "".join(f"{box}\n" for box in polygons), encoding="utf-8"
                        )
                        counts[split] += 1
                        positives[split] += bool(polygons)
        if not positives["train"] or not positives["val"]:
            raise ValueError("Both train and val must contain images with mapped objects.")
        metadata = {
            "path": output_dir.as_posix(), "train": "images/train", "val": "images/val",
            "names": list(classes),
        }
        if counts["test"]:
            metadata["test"] = "images/test"
        (stage / "data.yaml").write_text(yaml.safe_dump(metadata), encoding="utf-8")
        stage.rename(output_dir)
    print(f"YOLO data: {dict(counts)}. Images with objects: {dict(positives)}")
    return output_dir
