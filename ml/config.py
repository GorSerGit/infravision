from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ANNOTATED_DIR = DATA_DIR / "annotated"
OUTPUT_DIR = PROJECT_ROOT / "runs"
SEGMENTATION_DIR = ANNOTATED_DIR / "mgtc_segmentation"
CLASSIFIER_DIR = ANNOTATED_DIR / "mgtc_classifier"

MGTC_CLASSES = (
    "manhole_cover", "pole", "distribution_box", "cable_junction",
    "cable_hanger", "antenna", "transformer", "wire",
)
SEGMENTATION_WEIGHTS = OUTPUT_DIR / "segmentation" / "weights" / "best.pt"
CLASSIFIER_WEIGHTS = OUTPUT_DIR / "classifier" / "best.pt"
