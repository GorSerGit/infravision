"""Convert author-labeled road manhole boxes into independent classifier crops."""
import csv
import hashlib
import json
import math
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

ARCHIVE = Path("data/raw/road_manhole_cover_research/Well_combined.zip")
OUTPUT = Path("data/annotated/road_manhole_defects_v1")
LABELS = {"crack": {0: "absent", 1: "present"},
          "displaced_cover": {0: "absent", 3: "present"}}


def main():
    records = {task: [] for task in LABELS}
    used = set()
    for task in LABELS:
        (OUTPUT / task / "images").mkdir(parents=True, exist_ok=True)
    with ZipFile(ARCHIVE) as z:
        # Preserve the author's splits; when an exact duplicate exists, hold out the earliest protected copy.
        for split in ("test", "val", "train"):
            prefix = f"images/{split}/"
            for name in sorted(n for n in z.namelist() if n.startswith(prefix) and n.endswith(".jpg")):
                label_path = "labels/" + name[len("images/"):-4] + ".txt"
                boxes = [line.split() for line in z.read(label_path).decode("utf-8-sig").splitlines() if line.strip()]
                if not boxes or any(len(box) != 5 for box in boxes) or len({box[0] for box in boxes}) != 1:
                    continue
                category, *coords = max(boxes, key=lambda box: float(box[3]) * float(box[4]))
                category = int(category)
                if len(coords) != 4 or category not in (0, 1, 3):
                    continue
                x, y, w, h = map(float, coords)
                if not all(math.isfinite(value) for value in (x, y, w, h)) or min(w, h) <= 0:
                    continue
                with Image.open(BytesIO(z.read(name))) as source:
                    image = source.convert("RGB")
                key = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                if key in used:
                    continue
                crop = image.crop((max(0, math.floor((x-.57*w)*image.width)),
                                   max(0, math.floor((y-.57*h)*image.height)),
                                   min(image.width, math.ceil((x+.57*w)*image.width)),
                                   min(image.height, math.ceil((y+.57*h)*image.height))))
                if min(crop.size) < 20:
                    continue
                used.add(key)
                crop.thumbnail((640,640))
                for task, classes in LABELS.items():
                    if category not in classes:
                        continue
                    dest = f"images/{key[:24]}.jpg"
                    crop.save(OUTPUT / task / dest, quality=94)
                    records[task].append(dict(image=dest, split=split, severity=classes[category],
                                              group=key, source_image=name, author_class=category))
    # A separately reviewed Wikimedia photo supplements the rare validation class.
    review = Path("data/reviewed/manhole_states.csv")
    if review.is_file():
        with review.open(encoding="utf-8-sig", newline="") as stream:
            supplementary = next((row for row in csv.DictReader(stream)
                                  if row["group"] == "commons_142920816"
                                  and row["split"] == "val" and row["crack"] == "yes"
                                  and row["mask_review"] == "accept"), None)
        if supplementary:
            with Image.open(supplementary["image"]) as source, Image.open(supplementary["mask"]) as mask:
                x0, y0, x1, y1 = mask.getbbox()
                dx, dy = round(.07*(x1-x0)), round(.07*(y1-y0))
                crop = source.convert("RGB").crop((max(0,x0-dx),max(0,y0-dy),
                                                   min(source.width,x1+dx),min(source.height,y1+dy)))
                crop.thumbnail((640,640))
                dest = "images/commons_142920816.jpg"
                crop.save(OUTPUT / "crack" / dest, quality=94)
            records["crack"].append(dict(image=dest, split="val", severity="present",
                                         group="commons_142920816", author_class="reviewed_breakage",
                                         source_image="https://commons.wikimedia.org/wiki/File:Broken_Manhole_Cover_De_Globe_Tegelen.jpg"))
    result = {}
    for task, rows in records.items():
        counts = Counter((r["split"],r["severity"]) for r in rows)
        if not all(counts[(s,c)] for s in ("train","val","test") for c in ("present","absent")):
            raise ValueError(f"Incomplete {task}: {counts}")
        for filename, splits in (("annotations.csv",{"train","val"}),("test.csv",{"test"})):
            with (OUTPUT / task / filename).open("w",encoding="utf-8",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
                writer.writerows(r for r in rows if r["split"] in splits)
        result[task]={f"{s}:{c}":n for (s,c),n in counts.items()}
    (OUTPUT/"provenance.json").write_text(json.dumps({
        "source":"https://gitee.com/ljraindot/road-manhole-cover-dataset",
        "paper":"https://pmc.ncbi.nlm.nih.gov/articles/PMC11937264/",
        "annotation":"one largest author box per same-class source photo; no pixel masks",
        "classes":{"crack":"author Broken, includes breakage beyond cracks",
                   "displaced_cover":"author Misaligned"},
        "license":"verify repository data terms before redistribution",
        "counts":result,
    },indent=2),encoding="utf-8")
    print(result,flush=True)


if __name__=="__main__":
    main()
