"""Locate local exports and download optional Roboflow datasets."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from config import RAW_DIR


def segmentation_sources(paths=None):
    paths = paths or [RAW_DIR / "segmentation"]
    sources = {}
    for index, source in enumerate(paths):
        source = Path(source).resolve()
        if not (source / "data.yaml").is_file():
            raise ValueError(f"No data.yaml in segmentation export: {source}")
        sources[str(index)] = source
    return sources



ROBOFLOW_DATASETS = {
    "utility_poles": ("unstructured", "utility-pole-detection-birhf", 1),
    "telecom_tower": ("object-detection-yolo-c8gsd", "telecom-tower-object-detection", 1),
    "telephone_poles": ("cap6779", "utility-poles-yqm8t", 1),
    "insplad_seg": ("andreluizbvs", "insplad-seg", 4),
}


def download_roboflow(name):
    target = RAW_DIR / "roboflow" / name
    if (target / "data.yaml").is_file():
        return target
    if target.exists():
        raise ValueError(f"Incomplete export at {target}. Check it before retrying.")
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise ValueError("Set ROBOFLOW_API_KEY to download a Roboflow export.")
    try:
        from roboflow import Roboflow
    except ImportError as exc:
        raise ValueError("Install the optional roboflow package.") from exc
    target.parent.mkdir(parents=True, exist_ok=True)
    workspace, project, version = ROBOFLOW_DATASETS[name]
    with TemporaryDirectory(dir=target.parent) as temporary:
        export = Path(temporary) / "export"
        client = Roboflow(api_key=key)
        try:
            dataset = client.workspace(workspace).project(project).version(version)
            dataset.download("yolov8", location=str(export))
        except Exception:
            raise ValueError(f"Roboflow export failed for {name}. Check account access and the dataset version.") from None
        if not (export / "data.yaml").is_file():
            raise ValueError(f"No data.yaml in downloaded export for {name}.")
        export.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=tuple(ROBOFLOW_DATASETS))
    args = parser.parse_args()
    try:
        for name in args.names:
            print(download_roboflow(name))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")
