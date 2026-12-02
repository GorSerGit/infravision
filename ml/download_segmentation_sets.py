"""Download complete public releases for the infrastructure dataset inventory."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import re
import time
from zipfile import ZipFile

import requests

from config import RAW_DIR

HF = "https://huggingface.co/api/datasets"
ZENODO = "https://zenodo.org/api/records/21291309"
HF_DATA = {
    "ttpla_full": "grantmwilkinson/epri-transmission-ttpla",
    "epri_distribution_full": "grantmwilkinson/epri-distribution-inspection-imagery",
}


def metadata(url):
    response = requests.get(url, timeout=(15, 35))
    response.raise_for_status()
    return response.json()


def inventory():
    result = []
    for local, repo in HF_DATA.items():
        for split, parts in metadata(f"{HF}/{repo}/parquet")["default"].items():
            for index, url in enumerate(parts):
                result.append((Path(local) / split / f"{index:02}.parquet", url, None, None))
    for entry in metadata(ZENODO)["files"]:
        name = entry["key"]
        if name.endswith((".py", ".txt")) and name != "requirements.txt":
            continue
        result.append((Path("synthetic_manhole_full") / name,
                       f"{ZENODO}/files/{name}/content", entry["size"], entry["checksum"]))
    for entry in metadata("https://api.figshare.com/v2/articles/34329402")["files"]:
        result.append((Path("pd_defect_full") / entry["name"], entry["download_url"],
                       entry["size"], "md5:" + entry["computed_md5"]))
    result.append((Path("ohl_uk_full") / "OHL-UK.zip",
                   "https://pure.strath.ac.uk/ws/portalfiles/portal/304311324/OHL-UK.zip", None, None))
    for key, version, dest in (("twxp8xccsw", 9, "gtpld_full"), ("5n3fjgvfyz", 1, "insplad_full")):
        records = f"https://data.mendeley.com/public-api/datasets/{key}/files?folder_id=root&version={version}"
        for entry in metadata(records):
            info = entry["content_details"]
            result.append((Path(dest) / entry["filename"], info["download_url"],
                           info["size"], "sha256:" + info["sha256_hash"]))
    # Start each source promptly so a slow host does not delay the others.
    queues = {}
    for job in result:
        queues.setdefault(job[0].parts[0], []).append(job)
    return [queue[index] for index in range(max(map(len, queues.values())))
            for queue in queues.values() if index < len(queue)]


def validate(path, expected, checksum, suffix):
    if path.stat().st_size != expected:
        raise OSError(f"Size mismatch: {path.stat().st_size} != {expected}")
    if checksum:
        algorithm, digest = checksum.split(":", 1)
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, algorithm).hexdigest()
        if actual != digest:
            raise OSError(f"{algorithm} mismatch")
    if suffix == ".zip":
        with ZipFile(path) as archive:
            if not archive.namelist():
                raise OSError("Empty ZIP")
    if suffix == ".parquet":
        with path.open("rb") as stream:
            start = stream.read(4)
            stream.seek(-4, 2)
            if start != b"PAR1" or stream.read(4) != b"PAR1":
                raise OSError("Invalid Parquet header or footer")


def transfer(job, root):
    relative, url, size, checksum = job
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(7):
        try:
            if target.is_file():
                if size is None:
                    size = target.stat().st_size
                validate(target, size, checksum, target.suffix)
                return {"file": relative.as_posix(), "status": "verified", "bytes": size}
            offset = partial.stat().st_size if partial.exists() else 0
            if size is None or offset != size:
                headers = {"Accept-Encoding": "identity"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                with requests.get(url, headers=headers, stream=True, timeout=(15, 55)) as response:
                    if response.status_code == 416 and offset > 0:
                        complete = re.fullmatch(r"bytes \*/(\d+)", response.headers.get("Content-Range", ""))
                        if complete is not None and int(complete[1]) == offset:
                            validate(partial, offset, checksum, target.suffix)
                            partial.replace(target)
                            return {"file": relative.as_posix(), "status": "verified", "bytes": offset}
                    response.raise_for_status()
                    if checksum is None:
                        for redirect in response.history:
                            etag = redirect.headers.get("X-Linked-ETag", "").strip('"')
                            if re.fullmatch(r"[a-f0-9]{64}", etag):
                                checksum = "sha256:" + etag
                    if response.status_code == 206:
                        range_header = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers["Content-Range"])
                        if range_header is None or int(range_header[1]) != offset:
                            raise OSError("Unexpected Content-Range")
                        total = int(range_header[3])
                    else:
                        offset = 0
                        content_length = response.headers.get("Content-Length")
                        total = int(content_length) if content_length is not None else size
                    if size is not None and total != size:
                        raise OSError(f"Unexpected remote length {total}; expected {size}")
                    size = total
                    with partial.open("ab" if offset else "wb") as stream:
                        for block in response.iter_content(2**20):
                            stream.write(block)
                    if size is None:
                        size = partial.stat().st_size
            try:
                validate(partial, size, checksum, target.suffix)
            except OSError:
                if partial.stat().st_size >= size:
                    partial.unlink()
                raise
            partial.replace(target)
            return {"file": relative.as_posix(), "status": "verified", "bytes": size}
        except (OSError, KeyError, ValueError, requests.RequestException) as exc:
            if attempt == 6:
                return {"file": relative.as_posix(), "status": "failed", "error_type": type(exc).__name__,
                        "partial_bytes": partial.stat().st_size if partial.exists() else 0}
            time.sleep(min(20, 2 ** attempt))
    raise AssertionError("unreachable")


def show_status(root):
    groups = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        parts = path.relative_to(root).parts
        if len(parts) < 2:
            continue
        stats = groups.setdefault(parts[0], {"bytes_on_disk": 0, "completed_archives": 0, "partial_files": 0})
        try:
            with path.open("rb") as stream:
                stats["bytes_on_disk"] += stream.seek(0, 2)
        except OSError:
            continue
        if path.suffix == ".part":
            stats["partial_files"] += 1
        elif path.suffix in {".zip", ".parquet"}:
            stats["completed_archives"] += 1
    print(json.dumps(groups, indent=2, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--root", type=Path, default=RAW_DIR / "segmentation_full")
    args = parser.parse_args()
    if args.status:
        show_status(args.root)
        return
    jobs = inventory()
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "inventory.json").write_text(
        json.dumps([{"file": p.as_posix(), "url": u, "expected_bytes": n, "checksum": checksum}
                    for p, u, n, checksum in jobs], indent=2), encoding="utf-8")
    with (args.root / "downloads.jsonl").open("a", encoding="utf-8") as log, ThreadPoolExecutor(args.workers) as pool:
        tasks = [pool.submit(transfer, job, args.root) for job in jobs]
        failed = 0
        for task in as_completed(tasks):
            entry = task.result()
            record = json.dumps(entry)
            print(record, flush=True)
            log.write(record + "\n")
            log.flush()
            failed += entry["status"] == "failed"
    print(f"Verified {len(jobs) - failed}/{len(jobs)} files.", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
