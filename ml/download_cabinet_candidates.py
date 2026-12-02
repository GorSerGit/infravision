"""Collect attributed cabinet photo candidates from Wikimedia Commons."""
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from io import BytesIO
import json
import argparse
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from PIL import Image
import requests

from config import RAW_DIR

API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "InfrastructureDatasetCollector/1.0 (Wikimedia Commons attribution manifest; local computer vision research)"}
CATEGORIES = (
    "Telecommunications utility cabinets", "Telecommunications utility cabinets in the United States",
    "Serving area interface", "Utility cabinets", "Outdoor electrical enclosures",
    "Outdoor electrical enclosures in the United States", "Outdoor electrical enclosures in the United Kingdom",
    "Distribution cabinets", "DSLAM",
)


def query(category):
    params = {"action": "query", "format": "json", "generator": "categorymembers",
              "gcmtitle": f"Category:{category}", "gcmtype": "file", "gcmlimit": 50,
              "prop": "imageinfo", "iiprop": "url|extmetadata|mime|sha1", "iiurlwidth": 1000}
    while True:
        response = requests.get(API, params=params, headers=HEADERS, timeout=(12, 30))
        response.raise_for_status()
        result = response.json()
        if "error" in result:
            raise ValueError(result["error"])
        yield from result.get("query", {}).get("pages", {}).values()
        if "continue" not in result:
            return
        params.update(result["continue"])


def plain(info, name):
    value = info.get(name, {}).get("value", "")
    return unescape(re.sub(r"<[^>]*>", "", value)).strip()


def download(item):
    root, record = item
    image = root / record["file"]
    if not image.is_file():
        response = requests.get(record["image_url"], headers=HEADERS, timeout=(12, 35))
        if response.status_code in (400, 429):
            response = requests.get(record["original_url"], headers=HEADERS, timeout=(12, 35))
        response.raise_for_status()
        with Image.open(BytesIO(response.content)) as pixels:
            pixels.thumbnail((1000, 1000))
            with NamedTemporaryFile(dir=image.parent, suffix=".jpg", delete=False) as worker:
                name = Path(worker.name)
                pixels.convert("RGB").save(worker, format="JPEG", quality=91)
        name.replace(image)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manholes", action="store_true")
    args = parser.parse_args()
    target = "commons_manholes" if args.manholes else "commons_cabinets"
    categories = (
        "Manhole covers for MGTS", "Electronic communications manhole covers",
        "Manhole covers for Ministry of Communications (Soviet Union)",
        "Manhole covers for Saint Petersburg Telephone Network", "Manholes",
    ) if args.manholes else CATEGORIES
    root = RAW_DIR / "segmentation_full" / target
    (root / "images").mkdir(parents=True, exist_ok=True)
    records = {}
    for category in categories:
        for page in query(category):
            image = page["imageinfo"][0]
            info = image.get("extmetadata", {})
            license_name = plain(info, "LicenseShortName")
            if image.get("mime") != "image/jpeg" or not re.match("^(CC BY|CC0|Public domain)", license_name, re.I):
                continue
            pageid = page["pageid"]
            records.setdefault(pageid, {
                "file": f"images/commons_{pageid}.jpg", "title": page["title"], "category": category,
                "source_page": image["descriptionurl"], "image_url": image.get("thumburl", image["url"]),
                "original_url": image["url"], "author": plain(info, "Artist"),
                "license": license_name, "license_url": plain(info, "LicenseUrl"),
                "annotation_status": "unlabeled",
            })
    print(f"{len(records)} candidate photos with attribution metadata", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool, (root / "photos.jsonl").open("w", encoding="utf-8") as log:
        jobs = [pool.submit(download, (root, rec)) for rec in records.values()]
        count = 0
        for job in jobs:
            try:
                record = job.result()
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                log.flush()
                count += 1
            except (OSError, ValueError, requests.RequestException) as exc:
                print(f"Image skipped: {type(exc).__name__}", flush=True)
    print(f"Saved {count} images and attribution records", flush=True)


if __name__ == "__main__":
    main()
