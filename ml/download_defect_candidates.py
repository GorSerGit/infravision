"""Fetch attributed candidates for defect review; search terms are not labels."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import requests
from download_cabinet_candidates import API, HEADERS, download, plain

QUERIES = {
    "manhole": ('"broken manhole cover"', '"damaged manhole cover"', '"cracked manhole cover"'),
    "pole": ('incategory:"Damaged utility poles"', 'incategory:"Damaged telephone poles"', '"broken crossarm"'),
    "wire": ('incategory:"Downed power lines"', '"sagging power lines"', '"broken telephone wire"'),
    "cabinet": ('"rusty electrical cabinet"', '"damaged telephone cabinet"', '"damaged utility cabinet"'),
}


def main():
    root = Path("data/reviewed/targeted_sources")
    (root / "images").mkdir(parents=True, exist_ok=True)
    records = {}
    for kind, queries in QUERIES.items():
        for query in queries:
            r = requests.get(API, headers=HEADERS, timeout=(8, 20), params={
                "action": "query", "format": "json", "generator": "search",
                "gsrnamespace": 6, "gsrsearch": query, "gsrlimit": 10,
                "prop": "imageinfo", "iiprop": "url|extmetadata|mime", "iiurlwidth": 960,
            })
            if r.status_code != 200:
                print(f"Search skipped ({r.status_code}): {query}", flush=True)
                continue
            for page in r.json().get("query", {}).get("pages", {}).values():
                image = page.get("imageinfo", [{}])[0]
                meta = image.get("extmetadata", {})
                license_name = plain(meta, "LicenseShortName")
                if image.get("mime") != "image/jpeg" or not re.match(r"^(CC BY|CC0|Public domain)", license_name, re.I):
                    continue
                records.setdefault(page["pageid"], dict(
                    file=f"images/commons_{page['pageid']}.jpg", category=kind, query=query,
                    title=page["title"], source_page=image["descriptionurl"],
                    image_url=image.get("thumburl", image["url"]), original_url=image["url"],
                    author=plain(meta, "Artist"), license=license_name,
                    license_url=plain(meta,"LicenseUrl"), annotation_status="unreviewed",
                ))
    def fetch(record):
        try:
            return download((root,record))
        except (OSError, requests.RequestException) as exc:
            print(f"Skipped {record['title']}: {exc}", flush=True)
    manifest = root / "photos.jsonl"
    with ThreadPoolExecutor(max_workers=5) as pool, manifest.open("w", encoding="utf-8") as stream:
        for result in pool.map(fetch, records.values()):
            if result:
                stream.write(json.dumps(result,ensure_ascii=False)+"\n")
                stream.flush()
    print(f"Manifest: {manifest}",flush=True)

if __name__ == "__main__":
    main()
