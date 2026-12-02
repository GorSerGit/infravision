"""Download a small camera-disjoint pilot from the Zenodo manhole release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import yaml

from range_zip import RangeFile

ROOT_URL = "https://zenodo.org/api/records/21291309/files"
CAMERAS = {"train": ("cam01", 15), "val": ("cam09", 7), "test": ("cam12", 8)}
CLASS_IDS = {"open_manhole": 2, "closed_manhole": 3}


def select_rows(manifest, camera, limit):
    rows = [
        row for row in manifest if row["camera"] == camera
        and int(row["open_manhole_bbox_count"]) and int(row["closed_manhole_bbox_count"])
    ]
    return rows[::max(1, len(rows) // limit)][:limit]


def convert_split(manifest, output, split):
    camera, limit = CAMERAS[split]
    rows = select_rows(manifest, camera, limit)
    segmentation = output / "segmentation"
    classifier = output / "classifier"
    for path in (segmentation / "images" / split, segmentation / "labels" / split,
                 classifier / "crops" / split):
        path.mkdir(parents=True, exist_ok=True)
    records = []
    with RangeFile(f"{ROOT_URL}/{camera}.zip/content", chunk_size=4 * 1024**2) as source, ZipFile(source) as archive:
        for row in rows:
            frame = f"{camera}_{row['frame_id']}"
            with Image.open(BytesIO(archive.read(row["image_path"]))) as original:
                image = original.convert("RGB")
            width, height = image.size
            semantic = np.asarray(Image.open(BytesIO(archive.read(row["class_mask_path"]))))
            instances = np.asarray(Image.open(BytesIO(archive.read(row["instance_mask_path"]))))
            if semantic.shape[:2] != (height, width) or instances.shape[:2] != (height, width):
                raise ValueError(f"Mask sizes differ from image {frame}")
            if semantic.ndim == 3:
                semantic = semantic[..., 0]
            if instances.ndim == 3:
                instances = instances[..., 0]
            boxes = archive.read(row["bbox_path"]).decode("utf8").splitlines()
            polygons = []
            for index, line in enumerate(boxes):
                category, identity, *_ = line.split()
                if category not in CLASS_IDS:
                    continue
                mask = ((semantic == CLASS_IDS[category]) & (instances == int(identity))).astype("uint8")
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours:
                    continue
                contour = max(contours, key=cv2.contourArea)
                if len(contour) < 3 or cv2.contourArea(contour) < 4:
                    continue
                points = " ".join(f"{x / width:.7f} {y / height:.7f}" for x, y in contour[:, 0, :])
                polygons.append("0 " + points)
                x, y, w, h = cv2.boundingRect(contour)
                if min(w, h) < 10:
                    continue
                padding = max(4, round(max(w, h) * .15))
                crop = image.crop((max(0, x-padding), max(0, y-padding),
                                   min(width, x+w+padding), min(height, y+h+padding)))
                relative = f"crops/{split}/{frame}_{index}.jpg"
                crop.save(classifier / relative, quality=90)
                records.append((relative, split, "open" if category == "open_manhole" else "closed", frame))
            if polygons:
                image.thumbnail((960, 960))
                image.save(segmentation / "images" / split / f"{frame}.jpg", quality=90)
                (segmentation / "labels" / split / f"{frame}.txt").write_text(
                    "\n".join(polygons) + "\n", encoding="ascii")
            print(frame, len(polygons), flush=True)
    if {item[2] for item in records} != {"open", "closed"}:
        raise ValueError(f"Both states required in {split}; check masks and sample")
    return split, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    output = args.output.resolve()
    if (output / "segmentation" / "data.yaml").exists():
        raise ValueError(f"Dataset already prepared: {output}")
    with ThreadPoolExecutor(max_workers=3) as pool:
        splits = dict(pool.map(lambda s: convert_split(manifest, output, s), CAMERAS))
    for name, groups in (("annotations.csv", ("train", "val")), ("test.csv", ("test",))):
        with (output / "classifier" / name).open("w", encoding="utf8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image", "split", "severity", "group"))
            for split in groups:
                writer.writerows(splits[split])
    root = output / "segmentation"
    data = {"path": root.as_posix(), "names": ["manhole_cover"],
            **{split: f"images/{split}" for split in CAMERAS}}
    (root / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf8")
    print({split: len(rows) for split, rows in splits.items()}, flush=True)


if __name__ == "__main__":
    main()
