"""Download and prepare public research baselines."""
import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path, PurePosixPath
import random
import shutil
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from config import ANNOTATED_DIR, RAW_DIR

CRACKFOREST_URL = "https://codeload.github.com/cuilimeng/CrackForest-dataset/zip/refs/heads/master"
INSPLAD_URL = (
    "https://data.mendeley.com/public-files/datasets/5n3fjgvfyz/files/"
    "96707044-99bb-40b2-bf23-6fa1b41ab9b0/file_downloaded"
)
FAULT_ARCHIVE = "supervised_fault_classification.zip"


def download(source):
    import requests

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = RAW_DIR / ("CrackForest.zip" if source == "crackforest" else FAULT_ARCHIVE)
    if target.is_file():
        return target
    with TemporaryDirectory(dir=RAW_DIR) as temporary:
        archive = Path(temporary) / target.name
        if source == "crackforest":
            with requests.get(CRACKFOREST_URL, timeout=(15, 90), stream=True) as response:
                response.raise_for_status()
                with archive.open("wb") as output:
                    shutil.copyfileobj(response.raw, output, 1024 * 1024)
        else:
            from range_zip import RangeFile

            with RangeFile(INSPLAD_URL) as stream, ZipFile(stream) as remote:
                with remote.open(FAULT_ARCHIVE) as item, archive.open("wb") as output:
                    shutil.copyfileobj(item, output, 1024 * 1024)
        with ZipFile(archive) as check:
            if not check.namelist():
                raise ValueError("Downloaded an empty dataset archive.")
        try:
            archive.rename(target)
        except FileExistsError:
            with ZipFile(target) as check:
                if not check.namelist():
                    raise ValueError("Concurrent download published an empty dataset archive.")
    return target


def crackforest(archive, output):
    from io import BytesIO

    import cv2
    import numpy as np
    from PIL import Image
    from scipy.io import loadmat
    import yaml

    with ZipFile(archive) as data:
        images = sorted(name for name in data.namelist() if "/image/" in name and name.endswith(".jpg"))
        if len(images) < 10:
            raise ValueError("Expected the CrackForest JPEG dataset.")
        members = set(data.namelist())
        images = [
            name for name in images
            if name.replace("/image/", "/groundTruth/").removesuffix(".jpg") + ".mat" in members
        ]
        random.Random(42).shuffle(images)
        val_count = round(len(images) * 0.2)
        for index, name in enumerate(images):
            split = "val" if index < val_count else "train"
            image_path = Path(name)
            stem = image_path.stem
            annotation = (image_path.parent.parent / "groundTruth" / f"{stem}.mat").as_posix()
            with Image.open(BytesIO(data.read(name))) as image:
                width, height = image.size
            mask = loadmat(BytesIO(data.read(annotation)), simplify_cells=True)["groundTruth"]["Segmentation"]
            if mask.shape != (height, width) or not np.issubdtype(mask.dtype, np.integer):
                raise ValueError(f"Unexpected CrackForest mask: {annotation}")
            contours, _ = cv2.findContours((mask == 2).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            polygons = []
            for contour in contours:
                if cv2.contourArea(contour) <= 0:
                    continue
                coordinates = " ".join(f"{x / width:.7f} {y / height:.7f}" for x, y in contour[:, 0, :])
                polygons.append(f"0 {coordinates}\n")
            if not polygons:
                print(f"Skipped {stem}: no non-degenerate crack polygon")
                continue
            image_dir = output / "images" / split
            labels_dir = output / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            labels_dir.mkdir(parents=True, exist_ok=True)
            (image_dir / image_path.name).write_bytes(data.read(name))
            (labels_dir / f"{stem}.txt").write_text("".join(polygons), encoding="utf-8")
    return {"train": "images/train", "val": "images/val", "names": ["crack"]}


def insplad(archive, output, limit):
    labels = {
        "good": "none", "normal": "none", "rust": "rust", "corrosão": "rust",
        "bird-nest": "bird_nest", "missing-cap": "missing_cap",
    }
    randomizer = random.Random(42)
    groups = defaultdict(list)
    seen = set()
    with ZipFile(archive) as data:
        for name in data.namelist():
            path = PurePosixPath(name)
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            if len(path.parts) != 5 or path.parts[0] != "defect_supervised":
                raise ValueError(f"Unexpected InsPLAD image path: {name}")
            _, asset, split, label, _ = path.parts
            if split not in {"train", "val"} or label not in labels:
                raise ValueError(f"Unexpected InsPLAD split or label: {name}")
            groups[split, asset, labels[label]].append(name)
        if not groups:
            raise ValueError("InsPLAD classification ZIP contains no labeled images.")
        with (output / "annotations.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image", "split", "severity", "defect"))
            for split, asset, defect in sorted(groups, key=lambda group: (group[0] != "val", group[1:])):
                candidates = sorted(groups[split, asset, defect])
                randomizer.shuffle(candidates)
                count = 0
                for name in candidates:
                    pixels = data.read(name)
                    digest = hashlib.sha256(pixels).hexdigest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    relative = Path("crops") / split / (digest + PurePosixPath(name).suffix.lower())
                    destination = output / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(pixels)
                    severity = "normal" if defect == "none" else "defective"
                    writer.writerow((relative.as_posix(), split, severity, defect))
                    count += 1
                    if limit is not None and count >= limit:
                        break
                print(f"{split}/{asset}/{defect}: {count}/{len(candidates)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("crackforest", "insplad"))
    parser.add_argument("--archive", type=Path, help="Use a previously downloaded ZIP.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit-per-class", type=int, help="Cap training and validation samples per asset/fault.")
    args = parser.parse_args()
    output = (args.output or ANNOTATED_DIR / args.source).resolve()
    if output.exists():
        parser.error(f"Output exists: {output}")
    if args.limit_per_class is not None and args.limit_per_class < 2:
        parser.error("--limit-per-class must be at least 2.")
    archive = args.archive or download(args.source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "data"
        stage.mkdir()
        if args.source == "crackforest":
            import yaml

            metadata = crackforest(archive, stage)
            metadata["path"] = output.as_posix()
            (stage / "data.yaml").write_text(yaml.safe_dump(metadata), encoding="utf-8")
        else:
            insplad(archive, stage, args.limit_per_class)
        stage.rename(output)
    print(f"Dataset prepared: {output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, BadZipFile) as exc:
        raise SystemExit(f"Dataset preparation failed: {exc}") from exc
