"""Extract the complete PD-Defect conductor segmentation module by HTTP range."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import shutil
from zipfile import ZipFile

from config import RAW_DIR
from range_zip import RangeFile

URL = "https://ndownloader.figshare.com/files/69887037"
MODULE = ("PD-Defect-v1.0", "vegetation_conductor")
DEST = RAW_DIR / "segmentation_full" / "pd_defect_conductor"


def fetch_group(group):
    with RangeFile(URL, chunk_size=16 * 1024**2) as stream, ZipFile(stream) as archive:
        members = []
        for item in archive.infolist():
            parts = PurePosixPath(item.filename).parts
            if (item.is_dir() or parts[:2] != MODULE or len(parts) < 3
                    or ".." in parts or "\\" in item.filename):
                continue
            member_group = parts[2] if len(parts) > 3 else "_root"
            if member_group == group:
                members.append((item, DEST.joinpath(*parts[2:])))
        if not members:
            raise ValueError(f"No release files in {group}")
        size = sum(item.file_size for item, _ in members)
        print(f"{group}: {len(members)} files, {size / 1e6:.0f} MB", flush=True)
        for index, (item, target) in enumerate(sorted(members, key=lambda pair: pair[0].header_offset), 1):
            if target.is_file() and target.stat().st_size == item.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".part")
            with archive.open(item) as src, temporary.open("wb") as dst:
                shutil.copyfileobj(src, dst, 2**20)
            temporary.replace(target)
            if index % 100 == 0 or index == len(members):
                print(f"{group}: verified {index}/{len(members)}", flush=True)


def main():
    with RangeFile(URL, chunk_size=2 * 1024**2) as stream, ZipFile(stream) as archive:
        groups = {
            parts[2] if len(parts) > 3 else "_root"
            for item in archive.infolist()
            if not item.is_dir() and (parts := PurePosixPath(item.filename).parts)[:2] == MODULE and len(parts) > 2
        }
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch_group, sorted(groups)))
    print("Conductor segmentation module complete.", flush=True)


if __name__ == "__main__":
    main()
