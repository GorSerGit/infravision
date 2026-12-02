import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('image', type=Path)
    parser.add_argument('--types', nargs='+', choices=('tksh', 'rq'), required=True,
                        help='One type for all objects, or one per box in left-to-right order')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--conf', type=float, default=0.25)
    args = parser.parse_args()
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    weights = MobileNet_V3_Large_Weights.DEFAULT
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
    detector = YOLO(ROOT / 'models/segmentation/cabinet-seg.pt')
    result = detector.predict(image, conf=args.conf, iou=0.5, device=device, verbose=False)[0]
    raw = zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())
    boxes = sorted(raw, key=lambda item: (item[0][0] + item[0][2]) / 2)
    if len(args.types) > 1 and len(args.types) != len(boxes):
        parser.error(f'Got {len(boxes)} boxes and {len(args.types)} object types')
    args.output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result.plot(masks=False)[:, :, ::-1]).save(args.output / 'detections.jpg')
    objects = []
    if boxes:
        model = mobilenet_v3_large(weights=weights).to(device).eval()
        transform = weights.transforms()
        run = ROOT / 'runs/supplier_mobilenet_20261126_102132_950396'
        heads = {}
        for kind in set(args.types):
            checkpoint = torch.load(run / f'{kind}.pt', map_location='cpu', weights_only=True)
            state = checkpoint['state_dict']
            head = torch.nn.Linear(state['weight'].shape[1], len(checkpoint['labels']))
            head.load_state_dict(state)
            heads[kind] = head.to(device).eval(), checkpoint['labels']
        for index, (box, score) in enumerate(boxes):
            kind = args.types[0] if len(args.types) == 1 else args.types[index]
            x0, y0, x1, y1 = box
            dx, dy = (x1-x0)*0.05, (y1-y0)*0.05
            crop_box = (max(0, int(x0-dx)), max(0, int(y0-dy)),
                        min(image.width, round(x1+dx)), min(image.height, round(y1+dy)))
            crop = image.crop(crop_box)
            name = f'object_{index+1:02d}.jpg'
            crop.save(args.output / name)
            head, labels = heads[kind]
            with torch.inference_mode():
                features = model.avgpool(model.features(transform(crop).unsqueeze(0).to(device))).flatten(1)
                scores = head(torch.nn.functional.normalize(features)).softmax(1)[0].tolist()
            objects.append(dict(type=kind, box=box, crop_box=crop_box, detection_score=score,
                                state=labels[max(range(len(scores)), key=scores.__getitem__)],
                                probabilities=dict(zip(labels, scores)), crop=name))
    report = dict(image=str(args.image.resolve()), objects=objects)
    (args.output / 'predictions.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
