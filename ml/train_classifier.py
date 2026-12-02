"""Train the ResNet-50 crop classifier with optional defect and area labels."""
import csv
import hashlib
import json
import math
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms
from tqdm.auto import tqdm

from config import CLASSIFIER_DIR, OUTPUT_DIR
from mask_crop import masked_crop


class MultiHeadResNet(nn.Module):
    def __init__(self, classes, ratio=False, pretrained=False):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = models.resnet50(weights=weights)
        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.heads = nn.ModuleDict({
            task: nn.Sequential(nn.Dropout(0.3), nn.Linear(features, len(names)))
            for task, names in classes.items()
        })
        if ratio:
            self.heads["ratio"] = nn.Sequential(nn.Linear(features, 1), nn.Sigmoid())

    def forward(self, images):
        features = self.backbone(images)
        return {task: head(features) for task, head in self.heads.items()}


def image_transform(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


def read_annotations(root, *, masked=False):
    root = Path(root).resolve()
    manifest = root / "annotations.csv"
    splits = {"train": [], "val": []}
    if manifest.is_file():
        seen = {}
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"image", "split", "severity"} <= set(reader.fieldnames or ()):
                raise ValueError(f"Expected image,split,severity columns in {manifest}")
            for number, row in enumerate(reader, 2):
                try:
                    image = (root / row["image"]).resolve()
                    split = row["split"].strip()
                    severity = row["severity"].strip()
                    defect = (row.get("defect") or "").strip()
                    value = (row.get("ratio") or "").strip()
                    ratio = float(value) if value else None
                    if (not image.is_relative_to(root) or not image.is_file()
                            or split not in splits or not severity
                            or (ratio is not None and not 0 <= ratio <= 1)):
                        raise ValueError
                    mask = None
                    if masked:
                        mask_name = (row.get("mask") or "").strip()
                        mask = (root / mask_name).resolve()
                        if not mask_name or not mask.is_relative_to(root) or not mask.is_file():
                            raise ValueError("Invalid or missing mask")
                    group = (row.get("group") or "").strip()
                    if group and seen.setdefault(group, split) != split:
                        raise ValueError
                except (ValueError, TypeError, AttributeError) as exc:
                    raise ValueError(f"Invalid annotation, missing mask or group crossing splits: {manifest}:{number}") from exc
                record = (image, severity, defect, ratio)
                splits[split].append((*record, mask) if masked else record)
    else:
        if masked:
            raise ValueError(f'Masked training requires {manifest} with a mask column.')
        for split in splits:
            folder = root / split / "severity"
            if not folder.is_dir():
                raise ValueError(f"Expected {manifest} or {folder}")
            data = datasets.ImageFolder(folder)
            splits[split] = [
                (Path(image), data.classes[index], "", None) for image, index in data.samples
            ]
    if not all(splits.values()):
        raise ValueError("Classifier requires data in both train and val.")
    seen_images = {}
    seen_instances = set()
    image_hashes = {}
    for split, rows in splits.items():
        for image, *fields in rows:
            if image not in image_hashes:
                image_hashes[image] = hashlib.sha256(image.read_bytes()).digest()
            digest = image_hashes[image]
            if seen_images.setdefault(digest, split) != split:
                raise ValueError(f"Classifier image crosses splits: {image}")
            mask_digest = hashlib.sha256(fields[-1].read_bytes()).digest() if masked else None
            key = digest, mask_digest
            if key in seen_instances:
                raise ValueError(f"Duplicate classifier instance: {image}")
            seen_instances.add(key)
    classes = {}
    for column, task in ((1, "severity"), (2, "defect")):
        train = {row[column] for row in splits["train"]} - {""}
        val = {row[column] for row in splits["val"]} - {""}
        if task == "defect" and not train and not val:
            continue
        if train != val or len(train) < 2:
            raise ValueError(f"{task}: train and val must contain the same two or more classes.")
        classes[task] = sorted(train)
    ratio = [any(row[3] is not None for row in rows) for rows in splits.values()]
    if ratio[0] != ratio[1]:
        raise ValueError("Ratio labels are required in both splits when enabled.")
    return splits, classes, ratio[0]


class Crops(Dataset):
    def __init__(self, rows, classes, size, ratio):
        self.rows = rows
        self.classes = classes
        self.transform = image_transform(size)
        self.ratio = ratio

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, severity, defect, ratio, *masks = self.rows[index]
        with Image.open(path) as image:
            if masks:
                with Image.open(masks[0]) as mask:
                    pixels = self.transform(masked_crop(ImageOps.exif_transpose(image), mask))
            else:
                pixels = self.transform(image.convert("RGB"))
        labels = {"severity": self.classes["severity"].index(severity)}
        if "defect" in self.classes:
            labels["defect"] = self.classes["defect"].index(defect) if defect else -1
        if self.ratio:
            labels["ratio"] = ratio if ratio is not None else -1.0
        return pixels, labels


def classification_metrics(confusion, names):
    matrix = confusion.cpu()
    true_positive = matrix.diag()
    support = matrix.sum(1)
    predicted = matrix.sum(0)
    recall = true_positive / support.clamp_min(1)
    precision = true_positive / predicted.clamp_min(1)
    f1 = 2 * true_positive / (support + predicted).clamp_min(1)
    present = support > 0
    return {
        "accuracy": (true_positive.sum() / support.sum()).item(),
        "balanced_accuracy": recall[present].mean().item(),
        "macro_f1": f1[present].mean().item(),
        "per_class": {
            name: {"support": support[index].item(), "precision": precision[index].item(),
                   "recall": recall[index].item(), "f1": f1[index].item()}
            for index, name in enumerate(names)
        },
        "confusion_matrix": matrix.tolist(),
        "labels": names,
    }


def run_epoch(model, loader, device, optimizer=None, scaler=None, progress_desc=None):
    training = optimizer is not None
    use_amp = scaler is not None and scaler.is_enabled()
    model.train(training)
    valid = {}
    totals = {}
    ratio_absolute_error = 0.0
    classes = loader.dataset.classes
    confusion = {
        task: torch.zeros((len(names), len(names)), dtype=torch.long, device=device)
        for task, names in classes.items()
    }
    batches = tqdm(loader, desc=progress_desc, unit="batch", leave=False,
                   dynamic_ncols=True) if progress_desc else loader
    with torch.set_grad_enabled(training):
        for images, targets in batches:
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                predictions = model(images.to(device, non_blocking=use_amp, memory_format=torch.channels_last))
                losses = []
                for task, target in targets.items():
                    target = target.to(device, non_blocking=use_amp)
                    mask = target >= 0
                    count = int(mask.sum())
                    if not count:
                        continue
                    prediction = predictions[task][mask]
                    target = target[mask]
                    if task == "ratio":
                        prediction = prediction.flatten()
                        loss = F.smooth_l1_loss(prediction, target.float())
                        ratio_absolute_error += (prediction.detach() - target).abs().sum().item()
                    else:
                        loss = F.cross_entropy(prediction, target)
                        n = len(classes[task])
                        indices = target * n + prediction.detach().argmax(1)
                        confusion[task] += torch.bincount(indices, minlength=n * n).reshape(n, n)
                    losses.append(loss)
                    valid[task] = valid.get(task, 0) + count
                    totals[task] = totals.get(task, 0.0) + loss.detach().item() * count
            if progress_desc and totals:
                batches.set_postfix(loss=f"{sum(totals.values()) / sum(valid.values()):.4f}")
            if training:
                objective = sum(losses)
                if use_amp:
                    scaler.scale(objective).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    objective.backward()
                    optimizer.step()
    return {
        task: {
            "loss": totals[task] / count,
            **({"mae": ratio_absolute_error / count} if task == "ratio"
               else classification_metrics(confusion[task], classes[task])),
        }
        for task, count in valid.items()
    }

def train_classifier(data_dir=CLASSIFIER_DIR, *, epochs=50, batch=8, size=224,
                     device=None, workers=0, project=OUTPUT_DIR,
                     name="classifier", pretrained=True, masked=False,
                     patience=5, min_delta=0.0001):
    if epochs < 1:
        raise ValueError("Classifier requires at least one epoch.")
    if patience < 0 or not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError("Early stopping requires nonnegative patience and finite min_delta.")
    splits, classes, ratio = read_annotations(data_dir, masked=masked)
    if batch < 2 or size < 64 or len(splits["train"]) < 2:
        raise ValueError("Classifier needs batch >= 2, size >= 64 and at least two training images.")
    torch.manual_seed(42)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    loaders = {}
    for split, rows in splits.items():
        loaders[split] = DataLoader(
            Crops(rows, classes, size, ratio), batch_size=batch, shuffle=split == "train",
            num_workers=workers, pin_memory=device.type == "cuda",
            persistent_workers=workers > 0,
        )
    model = MultiHeadResNet(classes, ratio, pretrained).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    output = Path(project) / name
    output.mkdir(parents=True, exist_ok=False)
    best_loss = math.inf
    significant_loss = math.inf
    stale_epochs = 0
    best_epoch = 0
    stopped_early = False
    checkpoint = output / "best.pt"
    with (output / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
        for epoch in range(1, epochs + 1):
            train = run_epoch(model, loaders["train"], device, optimizer, scaler,
                              progress_desc=f"Train {epoch}/{epochs}")
            val = run_epoch(model, loaders["val"], device,
                            progress_desc=f"Val   {epoch}/{epochs}")
            record = json.dumps({"epoch": epoch, "train": train, "val": val}, allow_nan=False)
            print(record, flush=True)
            metrics.write(record + "\n")
            metrics.flush()
            scheduler.step()
            val_loss = sum(item["loss"] for item in val.values())
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                temporary = output / "best.tmp"
                torch.save({"state_dict": model.state_dict(), "classes": classes,
                            "ratio": ratio, "size": size, "epoch": epoch, "masked": masked}, temporary)
                temporary.replace(checkpoint)
            if val_loss < significant_loss - min_delta:
                significant_loss = val_loss
                stale_epochs = 0
            else:
                stale_epochs += 1
            if patience and stale_epochs >= patience and epoch < epochs:
                stopped_early = True
                print(f"Early stopping at epoch {epoch}: validation loss plateaued for "
                      f"{patience} epochs. Best checkpoint: epoch {best_epoch}.", flush=True)
                break
    (output / "training_summary.json").write_text(json.dumps({
        "epochs_completed": epoch, "epochs_requested": epochs,
        "stopped_early": stopped_early, "best_epoch": best_epoch,
        "best_validation_loss": best_loss, "patience": patience, "min_delta": min_delta,
    }, indent=2, allow_nan=False), encoding="utf-8")
    return checkpoint


class Classifier:
    def __init__(self, checkpoint, device):
        self.device = torch.device(device)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.classes = state["classes"]
        self.masked = state.get("masked", False)
        self.transform = image_transform(state["size"])
        self.model = MultiHeadResNet(self.classes, state["ratio"]).to(self.device).eval()
        self.model.load_state_dict(state["state_dict"])

    @torch.inference_mode()
    def __call__(self, image, *, top_k=1):
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        inputs = self.transform(image).unsqueeze(0).to(self.device)
        result = {}
        for task, prediction in self.model(inputs).items():
            if task == "ratio":
                result[task] = prediction.item()
                continue
            scores, labels = prediction.softmax(1)[0].topk(min(top_k, len(self.classes[task])))
            ranking = [
                {"class": self.classes[task][index], "confidence": score}
                for index, score in zip(labels.tolist(), scores.tolist())
            ]
            result[task] = dict(ranking[0])
            if top_k > 1:
                result[task]["candidates"] = ranking
        return result
