import json
from pathlib import Path
from PIL import ImageOps
from propose_masks import GroundedSegmenter, load_image, save

root=Path("data/raw/segmentation_full/commons_cabinets")
out=root/"proposals"
records=[json.loads(line) for line in (root/"photos.jsonl").read_text(encoding="utf-8").splitlines()]
records.sort(key=lambda r: ("telecommunications" not in r["category"].casefold(),r["file"]))
todo=[root/r["file"] for r in records if not (out/Path(r["file"]).name/"proposals.json").exists()][:105]
model=GroundedSegmenter("0")
for i, source in enumerate(todo,1):
    image=load_image(source)
    height,width=image.height,image.width
    small=image.copy()
    small.thumbnail((960,960))
    sx,sy=width/small.width,height/small.height
    objects=model.predict(small,"outdoor telecommunications cabinet. telephone distribution cabinet. utility cabinet.")
    for obj in objects:
        obj["mask_polygon_xy"]=[[x*sx,y*sy] for x,y in obj["mask_polygon_xy"]]
        obj["box_xyxy"]=[v*(sx if j%2==0 else sy) for j,v in enumerate(obj["box_xyxy"])]
    save(source,out/source.name,image,objects)
    print(f"{i}/{len(todo)}: {source.name} ({len(objects)} polygons)",flush=True)
