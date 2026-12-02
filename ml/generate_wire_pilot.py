"""Generate controlled wire scenes for a training smoke test, separate from real data."""
import argparse
import csv
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

WIDTH, HEIGHT = 640, 448


def scene(seed):
    rng = random.Random(seed)
    arrays = np.random.default_rng(seed)
    sky = np.array([rng.randint(104, 185), rng.randint(139, 199), rng.randint(171, 225)])
    grain = arrays.normal(0, rng.uniform(1, 5), (HEIGHT, WIDTH, 1))
    texture = Image.fromarray(arrays.integers(20, 255, (12, 18), dtype=np.uint8)).resize(
        (WIDTH, HEIGHT), Image.Resampling.BICUBIC
    ).filter(ImageFilter.GaussianBlur(11))
    clouds = np.maximum(np.asarray(texture, dtype=float) - 130, 0)[..., None] * .45
    gradient = np.linspace(-13, 26, HEIGHT)[:, None, None]
    image = Image.fromarray(np.clip(sky + grain + clouds + gradient, 0, 255).astype("uint8"))
    draw = ImageDraw.Draw(image)
    left = (rng.randint(38, 147), rng.randint(55, 186))
    right = (rng.randint(492, 603), rng.randint(55, 186))
    color = tuple(rng.randint(43, 96) for _ in range(3))
    for x, y in (left, right):
        width = rng.randint(8, 17)
        tilt = rng.randint(-16, 16)
        draw.polygon([(x-width, y-27), (x+width, y-27),
                      (x+tilt+width, HEIGHT), (x+tilt-width, HEIGHT)], fill=color)
        draw.line((x-23,y-5,x+23,y-5), fill=color, width=5)
    sag = rng.uniform(12, 69)
    gap = rng.uniform(.32, .68)
    half_gap = rng.uniform(.02, .085)
    color = tuple(rng.randint(20, 67) for _ in range(3))
    extra_drop = rng.uniform(82, 132)
    # Draw an independent adjacent cable in some scenes, in both paired variants.
    if rng.random() < .55:
        offset = rng.randint(16, 38)
        extra = rng.uniform(5, 23)
        draw.line([(left[0] + (right[0] - left[0]) * t,
                    left[1] + (right[1] - left[1]) * t - offset + 4 * extra * t * (1 - t))
                   for t in (i / 100 for i in range(101))],
                  fill=color, width=rng.randint(1, 3))
    return image, left, right, sag, gap, half_gap, extra_drop, color, rng.randint(3, 7)


def render(base, defect, present):
    image, left, right, normal_sag, gap, half_gap, extra_drop, color, width = base
    image = image.copy()
    draw = ImageDraw.Draw(image)
    sag = normal_sag + (extra_drop if defect == "sag" and present else 0)
    segments = [[]]
    for i in range(201):
        t = i / 200
        if defect == "break" and present and abs(t-gap) <= half_gap:
            if segments[-1]:
                segments.append([])
            continue
        x = left[0] + (right[0]-left[0])*t
        y = left[1] + (right[1]-left[1])*t + 4*sag*t*(1-t)
        segments[-1].append((x,y))
    for line in segments:
        if len(line)>1:
            draw.line(line,fill=color,width=width)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True)
    for defect in ("break","sag"):
        target=args.output/defect
        (target/"images").mkdir(parents=True)
        records=[]
        for split,seed_start,count in (("train",1000,160),("val",20000,48),("test",40000,48)):
            for seed in range(seed_start,seed_start+count):
                base=scene(seed)
                for present in (False,True):
                    category="present" if present else "absent"
                    name=f"images/{seed}_{category}.jpg"
                    render(base,defect,present).save(target/name,quality=92)
                    records.append(dict(image=name,split=split,severity=category,
                                        group=f"scene-{seed}",origin="synthetic"))
        for name,part in (("annotations.csv",[r for r in records if r["split"]!="test"]),
                          ("test_annotations.csv",[r for r in records if r["split"]=="test"])):
            with (target/name).open("w",encoding="utf-8",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(part)
        print(f"{defect}: 320 train, 96 val, 96 separate synthetic test images",flush=True)
    (args.output/"provenance.json").write_text(json.dumps({
        "origin":"procedural synthetic scenes",
        "intended_use":"classifier training smoke test",
        "break":"visible gap in one conductor",
        "sag":"controlled increase of deflection between two supports",
        "real_world_validation":False,
    },indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
