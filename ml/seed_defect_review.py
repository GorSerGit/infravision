"""Seed the defect review sheets from existing annotated photos and proposals."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw

from predict import load_image
from prepare_and_train_reviewed import DEFECTS, RAW, REVIEW, read_csv, write_csv


def annotated(root, split, label_id):
    images = {path.stem: path for path in (root / "images" / split).iterdir() if path.is_file()}
    labels = sorted((root / "labels" / split).glob("*.txt"))
    random.Random(42).shuffle(labels)
    for file in labels:
        if file.stem not in images:
            continue
        for index, line in enumerate(file.read_text(encoding="ascii").splitlines()):
            category, *coordinates = line.split()
            if int(category) == label_id and len(coordinates) >= 6:
                polygon = list(zip(map(float, coordinates[::2]), map(float, coordinates[1::2]), strict=True))
                yield images[file.stem], index, polygon, True


def proposals():
    for path in sorted((RAW / "commons_manholes" / "proposals").glob("*/proposals.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for index, obj in enumerate(data["objects"]):
            if len(obj["mask_polygon_xy"]) >= 3:
                yield Path(data["source"]), index, obj["mask_polygon_xy"], False


def seed(kind, samples, split, limit, unique_photos=False):
    table = REVIEW / f"{kind}_states.csv"
    assets = (REVIEW / f"{kind}_review_assets").resolve()
    assets.mkdir(parents=True, exist_ok=True)
    rows = read_csv(table) if table.exists() else []
    known = {Path(row["mask"]).resolve() for row in rows if row["mask"]}
    seen_sources = set()
    count = 0
    for source, index, polygon, normalized in samples:
        if count == limit:
            break
        source_key = source.resolve()
        if unique_photos and source_key in seen_sources:
            continue
        seen_sources.add(source_key)
        count += 1
        key = hashlib.sha256(f"{source.resolve()}:{index}".encode()).hexdigest()[:20]
        mask_path = assets / f"{key}.png"
        if mask_path in known:
            continue
        image = load_image(source)
        if normalized:
            polygon = [(x * image.width, y * image.height) for x, y in polygon]
        polygon = [tuple(point) for point in polygon]
        mask = Image.new("L", image.size)
        ImageDraw.Draw(mask).polygon(polygon, fill=255)
        if not mask.getbbox():
            continue
        mask.save(mask_path)
        aligned = assets / f"{key}.jpg"
        image.save(aligned, quality=95)
        ImageDraw.Draw(image).polygon(polygon, outline="red", width=4)
        image.thumbnail((960, 960))
        preview = assets / f"{key}_preview.jpg"
        image.save(preview)
        rows.append(dict(image=str(aligned), mask=str(mask_path), split=split,
                         group="", preview=str(preview),
                         mask_review="accept" if normalized else "",
                         **dict.fromkeys(DEFECTS[kind], "")))
        known.add(mask_path)
    fields = ("image", "mask", "split", "group", "preview", "mask_review", *DEFECTS[kind])
    write_csv(table, fields, rows)
    print(f"{table}: {len(rows)} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=50, help="Maximum candidates per type and split")
    parser.add_argument("--unique-photos", action="store_true",
                        help="Consider only one instance per source photo in this pass.")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    REVIEW.mkdir(parents=True, exist_ok=True)
    for kind, dataset in (("pole", "local_ohl_20261126_021942_011"),
                          ("wire", "local_ttpla_20261126_013256_643")):
        root = Path("data/annotated") / dataset
        for split in ("train", "val"):
            seed(kind, annotated(root, split, 0), split, args.limit, args.unique_photos)
    seed("manhole", proposals(), "", args.limit, args.unique_photos)


if __name__ == "__main__":
    main()
