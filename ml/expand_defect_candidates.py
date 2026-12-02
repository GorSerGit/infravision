import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
from download_cabinet_candidates import API, HEADERS, download, plain
queries={
"manhole":["displaced manhole cover","missing manhole cover","damaged drain cover","Bouche d'égout cassée","manhole cover broken"],
"cabinet":["electrical enclosure rust","rusty utility box","rusty electrical box","vandalised street cabinet","broken telephone junction box","damaged electrical enclosure","electrical cabinet corrosion","copper telephone local loop infrastructure broken pedestal"],
"pole":["incategory:\"Damaged telephone poles\"","broken wooden utility pole close up","wooden pole split","power pole broken crossarm","wooden telegraph pole damage"],
"wire":["incategory:\"Downed power lines\"","fallen telephone wire","power line hanging low","snapped power line","low hanging utility wire"],
}
root=Path("data/reviewed/targeted_sources")
manifest=root/"photos.jsonl"
records={r["file"]:r for r in map(json.loads,manifest.read_text(encoding="utf-8").splitlines())}
pending={}
for kind, qs in queries.items():
 for q in qs:
  try:
   resp=requests.get(API,headers=HEADERS,timeout=12,params={"action":"query","format":"json","generator":"search","gsrnamespace":6,"gsrsearch":q,"gsrlimit":16,"prop":"imageinfo","iiprop":"url|extmetadata|mime","iiurlwidth":1000})
   resp.raise_for_status()
   for p in resp.json().get("query",{}).get("pages",{}).values():
    i=p.get("imageinfo",[{}])[0]; m=i.get("extmetadata",{}); lic=plain(m,"LicenseShortName")
    if i.get("mime")!="image/jpeg" or not lic.startswith(("CC BY","CC0","Public domain")): continue
    key=f"images/commons_{p['pageid']}.jpg"
    if key not in records:
     pending.setdefault(key,dict(file=key,category=kind,query=q,title=p["title"],source_page=i["descriptionurl"],image_url=i.get("thumburl",i["url"]),original_url=i["url"],author=plain(m,"Artist"),license=lic,license_url=plain(m,"LicenseUrl"),annotation_status="unreviewed"))
  except (ValueError,requests.RequestException) as e:
   print(f"Query unavailable: {q}: {e}",flush=True)
print(f"New candidates: {len(pending)}",flush=True)
def fetch(r):
 try: return download((root,r))
 except (OSError,requests.RequestException) as e: print(f"Download skipped: {r['title']}: {e}",flush=True)
with ThreadPoolExecutor(max_workers=4) as pool, manifest.open("a",encoding="utf-8") as log:
 for r in pool.map(fetch,pending.values()):
  if r: log.write(json.dumps(r,ensure_ascii=False)+"\n"); log.flush()
