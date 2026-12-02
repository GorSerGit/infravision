"""Prepare reviewed datasets and run each available training job."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime

from PIL import Image, ImageDraw, ImageEnhance, ImageOps
import yaml
from predict import load_image
from prepare_local_segmentation import Export, RAW

REVIEW = Path("data/reviewed")
WIRE_PILOT = Path("data/annotated/wire_synthetic_pilot_v2")
WIRE_BREAK_RESEARCH = Path("data/annotated/wire_break_research_v1")
ROAD_MANHOLE_RESEARCH = Path("data/annotated/road_manhole_defects_v1")
DEFECTS = {
    "manhole": ("crack", "displaced_cover"),
    "pole": ("crack", "mount_damage"),
    "wire": ("break", "sag"),
    "cabinet": ("open_door", "corrosion", "deformation"),
}
CHOICES = {"yes": "present", "no": "absent"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cabinet_sources():
    root = RAW / "commons_cabinets" / "proposals"
    return sorted(root.glob("*/proposals.json"))


def cabinet_review(path, sources):
    known = {(row["photo"], row["index"]): row for row in read_csv(path)} if path.exists() else {}
    for source in sources:
        for index, _ in enumerate(json.loads(source.read_text(encoding="utf-8"))["objects"]):
            key = source.parent.name, str(index)
            if key in known:
                continue
            preview = path.parent / "cabinet_previews" / f"{source.parent.name}.{index}.jpg"
            preview.parent.mkdir(exist_ok=True)
            proposal = json.loads(source.read_text(encoding="utf-8"))
            image = load_image(Path(proposal["source"]))
            polygon = [tuple(point) for point in proposal["objects"][index]["mask_polygon_xy"]]
            if len(polygon) >= 3:
                ImageDraw.Draw(image).polygon(polygon, outline="red", width=5)
            image.thumbnail((960, 960))
            image.save(preview)
            known[key] = dict(photo=key[0], index=key[1], preview=str(preview),
                              decision="", split="", group="", **dict.fromkeys(DEFECTS["cabinet"], ""))
    write_csv(path, ("photo", "index", "preview", "decision", "split", "group", *DEFECTS["cabinet"]), known.values())
    return known


def cabinet_dataset(root, sources, reviews):
    accepted = []
    states = []
    groups = {}
    for source in sources:
        proposal = json.loads(source.read_text(encoding="utf-8"))
        objects = proposal["objects"]
        photo = source.parent.name
        rows = [reviews[(photo, str(index))] for index in range(len(objects))]
        if not rows or any(row["decision"] not in ("accept", "reject") for row in rows):
            continue
        selected = [(obj, row) for obj, row in zip(objects, rows, strict=True) if row["decision"] == "accept"]
        splits = {row["split"] for _, row in selected}
        keys = {row["group"].strip() for _, row in selected}
        if not selected or len(splits) != 1 or len(keys) != 1 or "" in keys:
            continue
        split = splits.pop()
        group = keys.pop()
        if split not in ("train", "val", "test"):
            continue
        if groups.setdefault(group, split) != split:
            raise ValueError(f"Cabinet group crosses splits: {group}")
        image_path = Path(proposal["source"])
        image = load_image(image_path)
        polygons = []
        for index, (obj, row) in enumerate(selected):
            polygon = [tuple(point) for point in obj["mask_polygon_xy"]]
            if len(polygon) < 3:
                raise ValueError(f"Invalid approved polygon: {photo}")
            polygons.append(("distribution_box", polygon))
            mask = Image.new("L", image.size)
            ImageDraw.Draw(mask).polygon(polygon, fill=255)
            mask_path = root.parent / "cabinet_masks" / f"{photo}.{index}.png"
            mask_path.parent.mkdir(exist_ok=True)
            mask.save(mask_path)
            aligned = mask_path.with_suffix(".jpg")
            image.save(aligned, quality=95)
            states.append(dict(image=str(aligned.resolve()), mask=str(mask_path.resolve()),
                               split=split, group=group, **{name: row[name] for name in DEFECTS["cabinet"]}))
        accepted.append((split, Path(photo).stem, image_path, polygons))
    if not {"train", "val"} <= {item[0] for item in accepted}:
        return False, states
    exporter = Export(root, ["distribution_box"], None)
    for split, name, source, polygons in accepted:
        exporter.add(split, name, load_image(source), polygons)
    exporter.finish(root.resolve())
    return True, states


def state_dataset(root, rows, defect):
    selected = [r for r in rows if r[defect] in CHOICES and r["split"] in ("train", "val", "test")
                and r.get("mask_review", "accept") == "accept"]
    if any({CHOICES[r[defect]] for r in selected if r["split"] == split} != set(CHOICES.values())
           for split in ("train", "val")):
        return None
    root.mkdir(parents=True)
    output = []
    group_splits = {}
    image_splits = {}
    for i, row in enumerate(selected):
        image = Path(row["image"])
        mask = Path(row["mask"])
        group = row["group"].strip()
        if not group:
            raise ValueError(f"Missing object group for {image}")
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        if (group_splits.setdefault(group, row["split"]) != row["split"]
                or image_splits.setdefault(digest, row["split"]) != row["split"]):
            raise ValueError(f"Object group or identical photo crosses splits: {image}")
        image_name = digest + image.suffix
        mask_name = f"mask_{i}{mask.suffix}"
        shutil.copyfile(image, root / image_name)
        shutil.copyfile(mask, root / mask_name)
        output.append(dict(image=image_name, mask=mask_name, split=row["split"],
                           group=group, severity=CHOICES[row[defect]], origin="original"))
    for severity in CHOICES.values():
        originals = [row for row in output if row["split"] == "train" and row["severity"] == severity]
        for index in range(max(0, 30 - len(originals))):
            row = originals[index % len(originals)]
            with Image.open(root / row["image"]) as source, Image.open(root / row["mask"]) as saved_mask:
                image = ImageOps.exif_transpose(source).convert("RGB")
                mask = saved_mask.convert("L")
            if image.size != mask.size:
                raise ValueError(f"Image and mask size differ: {row['image']}")
            factor = 0.82 + 0.36 * (index + 1) / 31
            image = ImageEnhance.Brightness(image).enhance(factor)
            if index % 2 == 0:
                image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
            new_image = f"aug_{severity}_{index:02}.png"
            new_mask = f"aug_{severity}_{index:02}_mask.png"
            image.save(root / new_image)
            mask.save(root / new_mask)
            output.append(dict(row, image=new_image, mask=new_mask, origin="augmented"))
    fields = ("image", "mask", "split", "group", "severity", "origin")
    write_csv(root / "annotations.csv", fields, [row for row in output if row["split"] != "test"])
    holdout = [row for row in output if row["split"] == "test"]
    if holdout:
        write_csv(root / "test.csv", fields, holdout)
    return root


def training_options(data, mode):
    if mode == "segmentation":
        options = ["--reuse-merged", "--merged", str(data), "--seg-epochs", "35",
                   "--seg-model", "models/yolo11n-seg.pt"]
    else:
        options = ["--classifier-data", str(data), "--clf-epochs", "20"]
        if mode == "masked":
            options += ["--masked-crops"]
        if mode in ("wire-synthetic", "wire-research"):
            options = ["--classifier-data", str(data), "--clf-epochs", "15", "--crop-size", "320"]
    return ["--stage", "segmentation" if mode == "segmentation" else "classifier",
            "--device", "0", "--batch", "8", "--workers", "2", *options]


def fingerprint(data, mode):
    digest = hashlib.sha256()
    digest.update(json.dumps(training_options(Path("DATASET"), mode)).encode())
    shared = ["run_all.py"]
    shared += (["train_segmentation.py", "models/yolo11n-seg.pt"] if mode == "segmentation"
               else ["train_classifier.py", "mask_crop.py"])
    for name in shared:
        digest.update(Path(name).read_bytes())
    inputs = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff",
              ".csv", ".txt", ".yaml", ".yml"}
    for path in sorted(data.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in inputs:
            continue
        digest.update(path.relative_to(data).as_posix().encode() + b"\0")
        if mode == "segmentation" and path == data / "data.yaml":
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            config.pop("path", None)
            digest.update(json.dumps(config, sort_keys=True).encode())
        else:
            with path.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def completed_checkpoint(name, mode, signature):
    relative = (Path("segmentation/weights/best.pt") if mode == "segmentation"
                else Path("classifier/best.pt"))
    markers = Path("runs").glob(f"reviewed_training_*/{name}/input_fingerprint.txt")
    for marker in sorted(markers, reverse=True):
        checkpoint = marker.parent / relative
        if checkpoint.is_file() and marker.read_text(encoding="ascii").strip() == signature:
            return checkpoint
    return None


def train(run, name, data, mode, signature):
    output = run / name
    subprocess.run([sys.executable, "run_all.py", "train",
                    *training_options(data, mode), "--output", str(output)], check=True)
    relative = ("segmentation/weights/best.pt" if mode == "segmentation" else "classifier/best.pt")
    checkpoint = output / relative
    if not checkpoint.is_file():
        raise ValueError(f"Training did not produce {checkpoint}")
    marker = output / "input_fingerprint.txt"
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(signature + "\n", encoding="ascii")
    temporary.replace(marker)
    return checkpoint


def main():
    REVIEW.mkdir(parents=True, exist_ok=True)
    run = Path("runs") / datetime.now().strftime("reviewed_training_%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True)
    sources = cabinet_sources()
    reviews = cabinet_review(REVIEW / "cabinet_masks.csv", sources)
    cabinet = run / "cabinet_dataset"
    cabinet_ready, cabinet_states = cabinet_dataset(cabinet, sources, reviews)
    pole_full = Path("data/annotated/pole_lean_full")
    pole_data = (pole_full if (pole_full / "annotations.csv").is_file()
                 and (pole_full / "test.csv").is_file()
                 else Path("data/annotated/pole_lean_pilot"))
    jobs = [
        ("cabinet-segmentation", cabinet if cabinet_ready else None, "segmentation"),
        ("manhole-open-closed", Path("data/annotated/local_manhole_20261126_024319_197/state_data"), "masked"),
        ("pole-lean", pole_data, "classification"),
    ]
    for kind, defects in DEFECTS.items():
        path = REVIEW / f"{kind}_states.csv"
        if not path.exists():
            write_csv(path, ("image", "mask", "split", "group", *defects), [])
        rows = read_csv(path)
        if kind == "cabinet":
            rows += cabinet_states
        for defect in defects:
            jobs.append((f"{kind}-{defect}", (rows, defect), "masked"))
    report = []
    prepare_only = "--prepare-only" in sys.argv[1:]
    force = "--force" in sys.argv[1:]
    real_only = "--real-only" in sys.argv[1:]
    for index, (name, data, mode) in enumerate(jobs, 1):
        done = 24 * (index - 1) // len(jobs)
        print(f"\n[{'#' * done}{'-' * (24 - done)}] {index}/{len(jobs)} {name}", flush=True)
        detail = ""
        origin = ""
        try:
            if isinstance(data, tuple):
                rows, defect = data
                road_data = ROAD_MANHOLE_RESEARCH / defect
                if (name in ("manhole-crack", "manhole-displaced_cover")
                        and (ROAD_MANHOLE_RESEARCH / "provenance.json").is_file()
                        and (road_data / "annotations.csv").is_file()):
                    data, mode, origin = road_data, "classification", "real_research_boxes"
                else:
                    data = state_dataset(run / f"{name}-dataset", rows, defect)
                if (data is None and name == "wire-break"
                        and (WIRE_BREAK_RESEARCH / "provenance.json").is_file()
                        and (WIRE_BREAK_RESEARCH / "annotations.csv").is_file()):
                    data, mode, origin = WIRE_BREAK_RESEARCH, "wire-research", "real_research"
                if data is None and name in ("wire-break", "wire-sag") and not real_only:
                    if not (WIRE_PILOT / "provenance.json").is_file():
                        subprocess.run([sys.executable, "generate_wire_pilot.py", str(WIRE_PILOT)],
                                       check=True)
                    data = WIRE_PILOT / defect
                    mode = "wire-synthetic"
                    origin = "synthetic_pilot"
            if data is None or not data.exists():
                status = "waiting_for_reviewed_data"
            else:
                signature = fingerprint(data, mode)
                checkpoint = None if force else completed_checkpoint(name, mode, signature)
                if checkpoint is not None:
                    status, detail = "reused", str(checkpoint)
                elif prepare_only:
                    status = "ready"
                else:
                    status, detail = "ok", str(train(run, name, data, mode, signature))
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            status, detail = "failed", str(exc)
        report.append(dict(job=name, status=status, origin=origin or "source_data", detail=detail))
        write_csv(run / "summary.csv", ("job", "status", "origin", "detail"), report)
        print(f"[{index}/{len(jobs)}] {status} {origin} {detail}", flush=True)
    print(f"Summary: {run / 'summary.csv'}", flush=True)
    return 1 if any(row["status"] == "failed" for row in report) else (
        2 if any(row["status"].startswith("waiting") for row in report) else 0)


if __name__ == "__main__":
    raise SystemExit(main())
