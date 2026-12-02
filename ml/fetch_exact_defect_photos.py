import json
from pathlib import Path
import requests
from download_cabinet_candidates import API,HEADERS,download,plain
titles={
"pole":["An old utility pole with torn cables and broken parts with clouds in the background (51150231263).jpg","Broken utility pole after May 2018 derecho outside Walden, NY.jpg","Hurricane Sandy snapped utility pole Kutztown PA.jpg"],
"wire":["Lignes électriques tombées et poteaux cassés.jpg","Lignes électriques tombées et poteaux cassés (43338).jpg"],
"cabinet":["Damaged Telstra pillar in Wagga Wagga.jpg","20251118 160101 Damaged utility box.jpg","Exposed wiring within a damaged electrical enclosure, likely for internet or power distribution.jpg","Vandalised telecoms cabinet, Pugsley Street, Newport - geograph.org.uk - 7266604.jpg"],
"manhole":["2004 Chuetsu earthquake Uplift of manhole, Nagaoka 01.jpg"],
}
root=Path("data/reviewed/targeted_sources")
p=root/"photos.jsonl"
known={r["file"] for r in map(json.loads,p.read_text(encoding="utf8").splitlines())}
mapping={"File:"+name:kind for kind,names in titles.items() for name in names}
r=requests.get(API,headers=HEADERS,timeout=20,params={"action":"query","format":"json","titles":"|".join(mapping),"prop":"imageinfo","iiprop":"url|extmetadata|mime","iiurlwidth":960})
r.raise_for_status()
with p.open("a",encoding="utf8") as log:
 for page in r.json().get("query",{}).get("pages",{}).values():
  if not page.get("imageinfo"): continue
  img=page["imageinfo"][0];m=img.get("extmetadata",{});lic=plain(m,"LicenseShortName")
  key=f"images/commons_{page['pageid']}.jpg"
  if key in known or img["mime"]!="image/jpeg" or not lic.startswith(("CC BY","CC0","Public domain")): continue
  row=dict(file=key,category=mapping.get(page["title"],"review"),title=page["title"],source_page=img["descriptionurl"],image_url=img.get("thumburl",img["url"]),original_url=img["url"],author=plain(m,"Artist"),license=lic,license_url=plain(m,"LicenseUrl"),annotation_status="unreviewed")
  try:
   download((root,row))
  except (requests.RequestException,OSError) as e:
   print("Skipped",page["title"],str(e),flush=True);continue
  log.write(json.dumps(row,ensure_ascii=False)+"\n");log.flush()
  print(key,page["title"],flush=True)
