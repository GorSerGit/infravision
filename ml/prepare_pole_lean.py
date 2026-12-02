"""Download a compact, split-preserving EPDCL pole lean benchmark."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from io import BytesIO
from pathlib import Path
import random
from urllib.parse import quote

from PIL import Image
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REPO = "EPDCL/pd-defect"
SUBSET = "pole_lean_assessment/classification"
CLASSES = ("Leaned", "Straight", "Rejected")


def download(item, root):
    split, label, path = item
    relative = Path(split) / label / (Path(path).stem + ".jpg")
    target = root / relative
    if not target.is_file():
        with requests.Session() as session:
            session.mount("https://", HTTPAdapter(max_retries=Retry(
                total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))))
            response = session.get(f"https://huggingface.co/datasets/{REPO}/resolve/main/{quote(path)}",
                                   timeout=(12, 30))
            response.raise_for_status()
        with Image.open(BytesIO(response.content)) as pixels:
            pixels.thumbnail((640, 640))
            target.parent.mkdir(parents=True, exist_ok=True)
            pixels.convert("RGB").save(target, quality=90)
    return relative.as_posix(), split, label.casefold()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    records = {}
    for split, limit in (("train", 30), ("val", 12), ("test", 12)):
        jobs = []
        for label in CLASSES:
            directory = f"{SUBSET}/{split}/{label}"
            response = requests.get(f"https://huggingface.co/api/datasets/{REPO}/tree/main/{directory}", timeout=30)
            response.raise_for_status()
            paths = sorted(item["path"] for item in response.json() if item["path"].lower().endswith((".jpg", ".jpeg", ".png")))
            rng.shuffle(paths)
            if len(paths) < limit:
                raise ValueError(f"Missing images in {directory}")
            jobs.extend((split, label, path) for path in paths[:limit])
        with ThreadPoolExecutor(max_workers=10) as pool:
            records[split] = list(pool.map(lambda item: download(item, root), jobs))
        print(f"Pole lean {split}: {len(records[split])} images", flush=True)
    for name, splits in (("annotations.csv", ("train", "val")), ("test.csv", ("test",))):
        with (root / name).open("w", newline="", encoding="utf8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image", "split", "severity"))
            for split in splits:
                writer.writerows(records[split])


if __name__ == "__main__":
    main()
