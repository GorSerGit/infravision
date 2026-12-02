"""Convert local infrastructure archives into split-preserving YOLO datasets."""
import argparse
from collections import defaultdict
import csv
from io import BytesIO
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import yaml

from config import RAW_DIR

RAW = RAW_DIR / "segmentation_full"
SPLITS = ("train", "val", "test")
TTPLA = {"cable": "wire", "tower_lattice": "transmission_tower",
         "tower_tucohy": "transmission_tower", "tower_wooden": "transmission_tower"}


class Export:
    def __init__(self, root, names, limit):
        self.root, self.names, self.limit = root, list(names), limit
        for split in SPLITS:
            (root / "images" / split).mkdir(parents=True)
            (root / "labels" / split).mkdir(parents=True)

    def add(self, split, name, image, annotations):
        lines = []
        for category, polygon in annotations:
            points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
            if len(points) < 3 or not np.isfinite(points).all():
                continue
            points /= (image.width, image.height)
            np.clip(points, 0, 1, out=points)
            if cv2.contourArea(points) == 0:
                continue
            values = " ".join(f"{v:.7f}" for v in points.flatten())
            lines.append(f"{self.names.index(category)} {values}")
        if not lines:
            return False
        image.thumbnail((1280, 1280))
        image.convert("RGB").save(self.root / "images" / split / f"{name}.jpg", quality=90)
        (self.root / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
        return True

    def finish(self, output):
        metadata = {"path": output.as_posix(), "names": self.names}
        for split in SPLITS:
            count = len(list((self.root / "images" / split).glob("*.jpg")))
            if count:
                metadata[split] = f"images/{split}"
                print(f"{split}: {count} images", flush=True)
        if not {"train", "val"} <= metadata.keys():
            raise ValueError("Preparation needs usable masks in both train and val.")
        (self.root / "data.yaml").write_text(yaml.safe_dump(metadata), encoding="utf8")


def local_parquet(out, source, poles, partial):
    from pyarrow import parquet

    mapping = {"pole": "pole"} if poles else TTPLA
    expected = dict(zip(SPLITS, (28, 6, 6) if poles else (6, 2, 2)))
    for split in SPLITS:
        paths = sorted((source / split).glob("*.parquet"))
        if not partial and len(paths) != expected[split]:
            raise ValueError(f"{split}: expected {expected[split]} completed Parquet files, found {len(paths)}")
        done = 0
        for shard, path in enumerate(paths):
            for batch in parquet.ParquetFile(path).iter_batches(batch_size=8):
                for row in batch.to_pylist():
                    notes = row["annotations"]
                    polygons = [(mapping[n], p) for n, p in
                                zip(notes["category_name"], notes["segmentation"], strict=True)
                                if n in mapping and p and len(p) >= 6 and len(p) % 2 == 0]
                    if polygons:
                        if not row["image"]["bytes"]:
                            raise ValueError(f"Missing image bytes in {path}")
                        image = Image.open(BytesIO(row["image"]["bytes"]))
                        if image.size != (row["width"], row["height"]):
                            raise ValueError("Image size differs from annotation.")
                        done += out.add(split, f"{shard}_{int(row['image_id'])}", image, polygons)
                    if out.limit and done >= out.limit:
                        break
                if out.limit and done >= out.limit:
                    break
            if out.limit and done >= out.limit:
                break


def contours(mask, width=1):
    image = (mask > 0).astype("uint8")
    if width > 1:
        image = cv2.dilate(image, np.ones((width, width), dtype="uint8"))
    regions, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [r[:, 0, :] for r in regions if len(r) >= 3 and cv2.contourArea(r) > 0]


def wire_rows(out, split, rows):
    done = 0
    for name, image, mask in rows:
        if mask.shape != (image.height, image.width):
            raise ValueError(f"Image and mask size differ: {name}")
        done += out.add(split, name, image, [("wire", p) for p in contours(mask, width=3)])
        if out.limit and done >= out.limit:
            break


def pld(out, source):
    from scipy.io import loadmat

    def training_rows(archive, files):
        for name in files:
            image = Image.open(BytesIO(archive.read(f"aug_data/0.0_0/{name}")))
            target = f"aug_gt/0.0_0/{Path(name).stem}.png"
            mask = np.asarray(Image.open(BytesIO(archive.read(target))).convert("L"))
            yield Path(name).stem, image, mask

    def test_rows(images, annotations):
        for name in sorted(images.namelist()):
            if not name.lower().endswith(".jpg"):
                continue
            image = Image.open(BytesIO(images.read(name)))
            target = str(Path(name).with_suffix(".mat")).replace("\\", "/")
            mask = loadmat(BytesIO(annotations.read(target)), simplify_cells=True)["groundTruth"]["Boundaries"]
            yield Path(name).stem, image, mask

    with ZipFile(source / "train.zip") as archive:
        train = sorted(Path(n).name for n in archive.namelist() if n.startswith("aug_data/0.0_0/") and n.endswith(".jpg"))
        random.Random(42).shuffle(train)
        count = max(1, round(len(train) * 0.15))
        wire_rows(out, "train", training_rows(archive, train[count:]))
        wire_rows(out, "val", training_rows(archive, train[:count]))
    with ZipFile(source / "test.zip") as images, ZipFile(source / "test_gt.zip") as annotations:
        wire_rows(out, "test", test_rows(images, annotations))


def gtpld(out, source):
    archive_path, = source.glob("*.zip")
    with ZipFile(archive_path) as archive:
        members = set(archive.namelist())
        groups = defaultdict(list)
        for member in sorted(members):
            if "/__MACOSX/" in member or member.startswith("__MACOSX/") or not member.lower().endswith(".bmp"):
                continue
            filename = Path(member).name
            if filename.startswith(("TV_VL_ORG_", "TY_VL_ORG_")):
                groups[filename[:2]].append(member)

        def rows(paths):
            for path in paths:
                mask_path = path.replace("VL_Original (", "VL_Ground_Truth (").replace("_VL_ORG", "_VL_GT")
                if mask_path not in members:
                    raise ValueError(f"Missing GTPLD wire mask for {Path(path).name}")
                image = Image.open(BytesIO(archive.read(path)))
                mask = np.asarray(Image.open(BytesIO(archive.read(mask_path))).convert("L"))
                yield Path(path).stem, image, mask

        # Preserve the two original flight groups rather than splitting adjacent frames.
        wire_rows(out, "train", rows(groups["TV"]))
        wire_rows(out, "val", rows(groups["TY"]))


def coco_rows(data, open_image, names):
    categories = {entry["id"]: names.get(entry["name"].casefold()) for entry in data["categories"]}
    polygons = defaultdict(list)
    for row in data["annotations"]:
        category = categories[row["category_id"]]
        if category and not row.get("iscrowd") and isinstance(row.get("segmentation"), list):
            polygons[row["image_id"]].extend(
                (category, points) for points in row["segmentation"]
                if isinstance(points, list) and len(points) >= 6 and len(points) % 2 == 0)
    for row in data["images"]:
        if polygons[row["id"]]:
            image = open_image(Path(row["file_name"]).name)
            yield str(row["id"]), image, polygons[row["id"]]


def pd_conductor(out, source):
    for split, remote_split in (("train", "train"), ("val", "valid")):
        folder = source / remote_split
        done = 0
        data = json.loads((folder / "_annotations.coco.json").read_text(encoding="utf-8-sig"))
        for name, image, polygons in coco_rows(data, lambda name: Image.open(folder / name), {"conductor": "wire"}):
            done += out.add(split, name, image, polygons)
            if out.limit and done >= out.limit:
                break


def substation(out, source):
    data = json.loads((source / "annotation.json").read_text(encoding="utf8"))
    records = sorted(data.values(), key=lambda row: row["filename"])
    random.Random(42).shuffle(records)
    split_size = round(len(records) * 0.15)
    groups = (records[2 * split_size:], records[:split_size], records[split_size:2 * split_size])
    for split, records in zip(SPLITS, groups):
        done = 0
        for index, row in enumerate(records):
            polygons = []
            for region in row["regions"]:
                shape = region["shape_attributes"]
                label = str(region["region_attributes"].get("type") or "").casefold()
                label = {"line": "wire", "tower": "transmission_tower"}.get(label)
                if label and shape["name"] == "polygon":
                    polygons.append((label, list(zip(shape["all_points_x"], shape["all_points_y"], strict=True))))
            if polygons:
                done += out.add(split, str(index), Image.open(source / "images" / row["filename"]), polygons)
            if out.limit and done >= out.limit:
                break


def ohl(out, source):
    prefix = "OHL-UK/Dataset"
    pairs = {
        "train": ("seg_instances_train.json", "Segmentation/images/train_seg"),
        "val": ("seg_instances_val.json", "Segmentation/images/val_seg"),
        "test": ("Seg_Test.json", "Test Images/Images"),
    }
    with ZipFile(source / "OHL-UK.zip") as archive:
        for split, (filename, folder) in pairs.items():
            data = json.loads(archive.read(f"{prefix}/Segmentation/jsons/{filename}"))

            def open_image(name):
                return Image.open(BytesIO(archive.read(f"{prefix}/{folder}/{name}")))

            done = 0
            for name, image, polygons in coco_rows(data, open_image, {"pole": "pole"}):
                done += out.add(split, name, image, polygons)
                if out.limit and done >= out.limit:
                    break


def manholes(out, source, partial):
    with (source / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        groups = defaultdict(list)
        for row in csv.DictReader(stream):
            if row["split"] in SPLITS and row["camera"]:
                groups[row["camera"]].append(row)
    root = out.root / "state_data"
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    states = {"open_manhole": (2, "open"), "closed_manhole": (3, "closed")}
    records = defaultdict(list)
    counts = defaultdict(int)
    for camera, rows in sorted(groups.items()):
        path = source / f"{camera}.zip"
        if not path.is_file():
            if partial:
                continue
            raise ValueError(f"Complete camera archive required: {path}")
        with ZipFile(path) as archive:
            for row in rows:
                split = row["split"]
                if out.limit and counts[split] >= out.limit:
                    break
                if not (int(row["open_manhole_bbox_count"]) or int(row["closed_manhole_bbox_count"])):
                    continue
                name = f"{camera}_{row['frame_id']}"
                image = Image.open(BytesIO(archive.read(row["image_path"]))).convert("RGB")
                semantic = np.asarray(Image.open(BytesIO(archive.read(row["class_mask_path"]))))
                instances = np.asarray(Image.open(BytesIO(archive.read(row["instance_mask_path"]))))
                if semantic.ndim == 3:
                    semantic = semantic[..., 0]
                if instances.ndim == 3:
                    instances = instances[..., 0]
                if semantic.shape != (image.height, image.width) or instances.shape != semantic.shape:
                    raise ValueError(f"Mask size differs from image: {name}")
                annotations = []
                for index, line in enumerate(archive.read(row["bbox_path"]).decode("utf8").splitlines()):
                    label, object_id, *_ = line.split()
                    if label not in states:
                        continue
                    cls, state = states[label]
                    mask = (semantic == cls) & (instances == int(object_id))
                    polygons = contours(mask)
                    if not polygons:
                        continue
                    polygon = max(polygons, key=cv2.contourArea)
                    annotations.append(("manhole_cover", polygon))
                    _, _, w, h = cv2.boundingRect(polygon)
                    if min(w, h) >= 10:
                        mask_path = f"masks/{name}_{index}.png"
                        Image.fromarray(mask.astype("uint8") * 255).save(root / mask_path)
                        records[split].append((f"images/{name}.jpg", mask_path, split, state, camera))
                if annotations:
                    if records[split] and records[split][-1][0] == f"images/{name}.jpg":
                        image.save(root / "images" / f"{name}.jpg", quality=90)
                    counts[split] += out.add(split, name, image, annotations)
    for name, splits in (("annotations.csv", ("train", "val")), ("test.csv", ("test",))):
        with (root / name).open("w", newline="", encoding="utf8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image", "mask", "split", "severity", "group"))
            for split in splits:
                writer.writerows(records[split])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("ttpla", "epri", "pldu", "pldm", "gtpld", "pd-wire", "ohl", "substation", "manhole"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--partial", action="store_true", help="Allow incomplete EPRI, TTPLA or manhole downloads.")
    parser.add_argument("--limit", type=int, help="Limit images per split for a conversion test.")
    args = parser.parse_args()
    spec = {
        "ttpla": ("ttpla_full", ("wire", "transmission_tower"), lambda out, src: local_parquet(out, src, False, args.partial)),
        "epri": ("epri_distribution_full", ("pole",), lambda out, src: local_parquet(out, src, True, args.partial)),
        "pldu": ("pldu", ("wire",), pld),
        "pldm": ("pldm", ("wire",), pld),
        "gtpld": ("gtpld_full", ("wire",), gtpld),
        "pd-wire": ("pd_defect_conductor", ("wire",), pd_conductor),
        "ohl": ("ohl_uk_full", ("pole",), ohl),
        "substation": ("power_equipment_substation", ("wire", "transmission_tower"), substation),
        "manhole": ("synthetic_manhole_full", ("manhole_cover",), lambda out, src: manholes(out, src, args.partial)),
    }
    output = args.output.resolve()
    if output.exists() or (args.limit is not None and args.limit < 1):
        parser.error("Choose a new output directory and a positive --limit.")
    subdir, names, convert = spec[args.dataset]
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=output.parent) as temporary:
            stage = Path(temporary) / "data"
            export = Export(stage, names, args.limit)
            convert(export, RAW / subdir)
            export.finish(output)
            stage.rename(output)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"Dataset preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
