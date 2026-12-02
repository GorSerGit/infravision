"""Train both stages or run the saved models on a photo."""
import argparse
from pathlib import Path

from config import CLASSIFIER_DIR, CLASSIFIER_WEIGHTS, OUTPUT_DIR, SEGMENTATION_DIR, SEGMENTATION_WEIGHTS


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected an integer >= 1")
    return value


def probability(value):
    value = float(value)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("expected a probability in (0, 1]")
    return value


def train(args):
    from data_converter import merge_yolo_datasets, read_names
    from data_loader import segmentation_sources
    from train_classifier import read_annotations, train_classifier
    from train_segmentation import train_segmentation

    if args.workers < 0:
        raise ValueError("--workers must be zero or greater.")
    project = args.output.resolve()
    segmentation = args.stage in ("all", "segmentation")
    classifier = args.stage in ("all", "classifier")
    for enabled, name in ((segmentation, "segmentation"), (classifier, "classifier")):
        if enabled and (project / name).exists():
            raise ValueError(f"Run exists: {project / name}. Choose a new --output.")
    if classifier:
        if args.batch < 2 or args.crop_size < 64:
            raise ValueError("Classifier requires --batch >= 2 and --crop-size >= 64.")
        if segmentation:
            read_annotations(args.classifier_data, masked=args.masked_crops)
    if segmentation:
        data = args.merged / "data.yaml"
        if args.reuse_merged:
            if args.seg_data or args.native_classes:
                raise ValueError("--reuse-merged cannot be combined with --seg-data or --native-classes.")
            if not data.is_file():
                raise ValueError(f"Prepared dataset not found: {data}")
        else:
            sources = segmentation_sources(args.seg_data)
            if args.native_classes:
                if len(sources) != 1:
                    raise ValueError("--native-classes requires one YOLO export.")
                root = next(iter(sources.values()))
                names = read_names(root / "data.yaml")
                classes = tuple(names[index] for index in range(len(names)))
                merge_yolo_datasets(sources, args.merged, classes=classes)
            else:
                merge_yolo_datasets(sources, args.merged)
        weights = train_segmentation(
            data, args.seg_model, epochs=args.seg_epochs, batch=args.batch,
            imgsz=args.imgsz, device=args.device, workers=args.workers, project=project,
        )
        print(f"Segmentation checkpoint: {weights}", flush=True)
    if classifier:
        device = "cuda:0" if args.device == "0" else args.device
        weights = train_classifier(
            args.classifier_data, epochs=args.clf_epochs, batch=args.batch,
            size=args.crop_size, device=device, workers=args.workers, project=project,
            pretrained=not args.no_pretrained_classifier, masked=args.masked_crops,
            patience=args.clf_patience, min_delta=args.clf_min_delta,
        )
        print(f"Classifier checkpoint: {weights}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--stage", choices=("all", "segmentation", "classifier"), default="all")
    training.add_argument("--seg-data", action="append", type=Path)
    training.add_argument("--merged", type=Path, default=SEGMENTATION_DIR)
    training.add_argument("--reuse-merged", action="store_true")
    training.add_argument("--native-classes", action="store_true")
    training.add_argument("--classifier-data", type=Path, default=CLASSIFIER_DIR)
    training.add_argument("--masked-crops", action="store_true", help="Use instance masks listed in annotations.csv.")
    training.add_argument("--seg-model", default="yolo11n-seg.pt")
    training.add_argument("--no-pretrained-classifier", action="store_true")
    training.add_argument("--seg-epochs", type=positive, default=100)
    training.add_argument("--clf-epochs", type=positive, default=50)
    training.add_argument("--clf-patience", type=int, default=5,
                          help="Stop after this many epochs without sufficient validation improvement (0 disables).")
    training.add_argument("--clf-min-delta", type=float, default=0.0001,
                          help="Minimum decrease in validation loss that resets patience.")
    training.add_argument("--batch", type=positive, default=8)
    training.add_argument("--workers", type=int, default=0)
    training.add_argument("--imgsz", type=positive, default=640)
    training.add_argument("--crop-size", type=positive, default=224)
    training.add_argument("--device", choices=("cpu", "0"))
    training.add_argument("--output", type=Path, default=OUTPUT_DIR)

    predict = commands.add_parser("predict")
    predict.add_argument("source", type=Path)
    predict.add_argument("--seg-weights", type=Path, default=SEGMENTATION_WEIGHTS)
    predict.add_argument("--clf-weights", type=Path, default=CLASSIFIER_WEIGHTS)
    predict.add_argument("--device", choices=("cpu", "0"))
    predict.add_argument("--conf", type=probability, default=0.25)
    predict.add_argument("--output", type=Path, default=OUTPUT_DIR / "prediction")

    predict.add_argument("--segmentation-only", action="store_true")
    predict.add_argument("--case-clf", action="append", nargs=2, metavar=("CLASS", "WEIGHTS"))
    classify = commands.add_parser("classify")
    classify.add_argument("source", type=Path)
    classify.add_argument("--clf-weights", type=Path, default=CLASSIFIER_WEIGHTS)
    classify.add_argument("--device", choices=("cpu", "0"))

    for command in (predict, classify):
        command.add_argument("--top-k", type=positive, default=3)

    args = parser.parse_args()
    try:
        if args.command == "train":
            train(args)
        else:
            from predict import classify_image, predict_image

            if args.command == "classify":
                classify_image(args.source, args.clf_weights, device=args.device, top_k=args.top_k)
                return

            routes = {}
            for category, path in args.case_clf or ():
                if category in routes:
                    raise ValueError(f"Duplicate --case-clf for {category}")
                routes[category] = Path(path)
            if routes and args.segmentation_only:
                raise ValueError("--case-clf cannot be combined with --segmentation-only.")
            weights = None if args.segmentation_only or routes else args.clf_weights
            predict_image(args.source, args.seg_weights, weights, args.output,
                          device=args.device, conf=args.conf, case_weights=routes, top_k=args.top_k)
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
