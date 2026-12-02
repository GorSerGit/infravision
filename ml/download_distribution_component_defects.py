from pathlib import Path
import hashlib,json,requests
from zipfile import ZipFile
root=Path("data/raw/distribution_component_defects")
root.mkdir(exist_ok=True)
r=requests.get("https://zenodo.org/api/records/3972451",timeout=18);r.raise_for_status();m=r.json()
f=m["files"][0]; p=root/f["key"]
if not p.is_file():
 tmp=p.with_suffix(".part")
 with requests.get(f["links"]["self"],stream=True,timeout=(12,60)) as response:
  response.raise_for_status()
  with tmp.open("wb") as out:
   for b in response.iter_content(1024*1024):out.write(b)
 if tmp.stat().st_size!=f["size"]:raise ValueError("Wrong archive size")
 with tmp.open("rb") as stream: digest=hashlib.file_digest(stream,"md5").hexdigest()
 if f.get("checksum") and f["checksum"]!="md5:"+digest:raise ValueError("Checksum mismatch")
 tmp.replace(p)
(root/"source.json").write_text(json.dumps({"record":"https://zenodo.org/records/3972451","metadata":m["metadata"],"file":f},ensure_ascii=False,indent=2),encoding="utf8")
with ZipFile(p) as z: print(len(z.namelist()),z.namelist()[:20])
