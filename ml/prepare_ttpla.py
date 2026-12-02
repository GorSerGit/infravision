"""Build a small, split-preserving YOLO segmentation set from TTPLA polygons."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import argparse

from PIL import Image
import requests
import yaml


def prepare(root, sizes, poles=False):
    root = root.resolve()
    classes = ["pole"] if poles else ["wire", "transmission_tower"]
    source = "grantmwilkinson/epri-distribution-inspection-imagery" if poles else "grantmwilkinson/epri-transmission-ttpla"
    mapping = {"pole": 0} if poles else {
        "cable": 0, "tower_lattice": 1, "tower_tucohy": 1, "tower_wooden": 1,
    }
    for split, limit in sizes.items():
        response = requests.get("https://datasets-server.huggingface.co/rows", params={
            "dataset": source, "config": "default",
            "split": split, "offset": 0, "length": limit}, timeout=45)
        response.raise_for_status()
        rows = [item["row"] for item in response.json()["rows"]]
        def convert(row):
            lines = []
            annotations = row["annotations"]
            for name, points in zip(annotations["category_name"], annotations["segmentation"], strict=True):
                if name not in mapping or not points or len(points) < 6 or len(points) % 2:
                    continue
                category = mapping[name]
                dimensions = (row["width"], row["height"])
                coords = " ".join(f"{min(1, max(0, v / dimensions[i % 2])):.7f}" for i, v in enumerate(points))
                lines.append(f"{category} {coords}")
            if not lines:
                return False
            image = requests.get(row["image"]["src"], timeout=45)
            image.raise_for_status()
            path = Path(str(row["image_id"])).name
            with Image.open(BytesIO(image.content)) as pixels:
                pixels.thumbnail((960, 960))
                pixels.convert("RGB").save(root / "images" / split / f"{path}.jpg", quality=90)
            (root / "labels" / split / f"{path}.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
            return True
        for folder in ("images", "labels"):
            (root / folder / split).mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            count = sum(pool.map(convert, rows))
        if not count:
            raise ValueError(f"No valid {split} annotations")
        print(f"{source} {split}: {count} images", flush=True)
    metadata = {"path": root.as_posix(), "names": classes}
    metadata.update({split: f"images/{split}" for split in sizes})
    (root / "data.yaml").write_text(yaml.safe_dump(metadata), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--poles", action="store_true", help="Use polygons of distribution poles from EPRI.")
    args = parser.parse_args()
    sizes = {"train": 36, "val": 15, "test": 15} if args.poles else {"train": 60, "val": 18, "test": 18}
    prepare(args.output, sizes, args.poles)
