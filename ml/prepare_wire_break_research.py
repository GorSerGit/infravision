"""Prepare the authored broken/normal archive for internal evaluation."""
import csv
import hashlib
from collections import Counter
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import random
from urllib.parse import quote
from zipfile import ZipFile

from PIL import Image, ImageOps
import requests

REPO="https://github.com/LiuFang00/Power-Line-Anomaly-Detection-Dataset"
RAW="https://raw.githubusercontent.com/LiuFang00/Power-Line-Anomaly-Detection-Dataset/main/"
ARCHIVES={"present":["data/Broken/B0-73.zip"],
          "absent":["data/Normal/1 - 39.zip","data/Normal/40 - 90.zip","data/Normal/above 100.zip"]}


def main():
    raw=Path("data/raw/wire_break_research")
    target=Path("data/annotated/wire_break_research_v1")
    raw.mkdir(parents=True,exist_ok=True)
    (target/"images").mkdir(parents=True,exist_ok=True)
    rows=[]
    seen={}
    for label,paths in ARCHIVES.items():
        group=[]
        for remote in paths:
            archive=raw/PurePosixPath(remote).name
            url=RAW+quote(remote)
            if not archive.is_file():
                response=requests.get(url,timeout=(10,80));response.raise_for_status()
                tmp=archive.with_suffix(".part");tmp.write_bytes(response.content);tmp.replace(archive)
            with ZipFile(archive) as z:
                for member in sorted(z.namelist()):
                    p=PurePosixPath(member)
                    if p.suffix.lower() not in (".jpg",".jpeg",".png") or "__MACOSX" in p.parts or p.name.startswith("._"):
                        continue
                    with Image.open(BytesIO(z.read(member))) as source:
                        image=ImageOps.exif_transpose(source).convert("RGB")
                    key=hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
                    if key in seen:
                        if seen[key]!=label: raise ValueError(f"Conflicting labels: {member}")
                        continue
                    seen[key]=label
                    image.thumbnail((960,960))
                    path=f"images/{key[:24]}.jpg"
                    image.save(target/path,quality=92)
                    group.append(dict(image=path,severity=label,group=key,source=url,archive_member=member))
        random.Random(42).shuffle(group)
        test=min(30,max(0,len(group)-31))
        val=min(30,max(0,len(group)-24-test))
        if min(test,val)<1: raise ValueError(f"Too few unique {label} images: {len(group)}")
        for i,row in enumerate(group):
            row["split"]="test" if i<test else ("val" if i<test+val else "train")
        rows.extend(group)
    for name,split_set in (("annotations.csv",{"train","val"}),("test.csv",{"test"})):
        with (target/name).open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
            writer.writerows(r for r in rows if r["split"] in split_set)
    summary={f"{s}:{label}":count for (s,label),count in Counter((r["split"],r["severity"]) for r in rows).items()}
    (target/"provenance.json").write_text(json.dumps(dict(source=REPO,counts=summary,
        license="No redistribution license verified; local research only",
        label_scope="author-labeled broken overhead power lines; verify transfer to telecom"),indent=2),encoding="utf-8")
    print(summary,flush=True)


if __name__=="__main__":
    main()
