import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

ROOT = Path(__file__).resolve().parent
LABELS = ('normal', 'damaged')


def metrics(expected, predicted):
    counts = Counter(zip(expected, predicted))
    recalls, f1 = [], []
    for label in range(2):
        tp = counts[label, label]
        actual = expected.count(label)
        reported = predicted.count(label)
        recalls.append(tp / actual)
        f1.append(2 * tp / (actual + reported))
    return dict(accuracy=sum(counts[i, i] for i in range(2)) / len(expected),
                balanced_accuracy=sum(recalls) / 2, macro_f1=sum(f1) / 2,
                confusion_matrix=[[counts[i, j] for j in range(2)] for i in range(2)])


def main():
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    weights = MobileNet_V3_Large_Weights.DEFAULT
    transform = weights.transforms()
    model = mobilenet_v3_large(weights=weights).to(device).eval()
    run = ROOT / 'runs' / ('supplier_mobilenet_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True)
    for kind in ('tksh', 'rq'):
        data = ROOT / 'data' / 'annotated' / 'supplier_dss' / kind
        rows = []
        for name in ('annotations.csv', 'test.csv'):
            with (data / name).open(encoding='utf-8-sig', newline='') as f:
                rows.extend(csv.DictReader(f))
        groups = {}
        for row in rows:
            split = row['split']
            group = row['group']
            if group in groups and groups[group] != split:
                raise ValueError(f'Object group crosses splits: {group}')
            groups[group] = split
        print(kind, 'strata', dict(Counter((r['split'], r['severity']) for r in rows)), flush=True)
        features, targets = {}, {}
        for split in ('train', 'val', 'test'):
            subset = [r for r in rows if r['split'] == split]
            if set(r['severity'] for r in subset) != {'normal','coating','mechanical'}:
                raise ValueError(f'Missing stratum in {kind} {split}')
            images = []
            for row in subset:
                with Image.open(data / row['image']) as im:
                    images.append(transform(im.convert('RGB')))
            with torch.no_grad():
                maps = model.features(torch.stack(images).to(device))
                features[split] = torch.nn.functional.normalize(model.avgpool(maps).flatten(1)).cpu()
            targets[split] = torch.tensor([int(r['severity'] != 'normal') for r in subset])
        penalty = targets['train'].bincount().float().reciprocal()
        fits = []
        for strength in (0.0001, 0.001, 0.01, 0.1):
            head = torch.nn.Linear(features['train'].shape[1], 2)
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)
            optimizer = torch.optim.LBFGS(head.parameters(), max_iter=80, line_search_fn='strong_wolfe')

            def closure():
                optimizer.zero_grad()
                scores = head(features['train'])
                loss = torch.nn.functional.cross_entropy(scores, targets['train'], weight=penalty)
                loss = loss + strength * head.weight.square().sum()
                loss.backward()
                return loss

            optimizer.step(closure)
            val = metrics(targets['val'].tolist(), head(features['val']).argmax(1).tolist())
            fits.append((val['macro_f1'], val['balanced_accuracy'], strength, head))
        _, _, strength, head = max(fits, key=lambda x: x[:3])
        probs = head(features['test']).detach().softmax(1)
        report = metrics(targets['test'].tolist(), probs.argmax(1).tolist())
        report.update(labels=LABELS, regularization=strength, predictions=[
            dict(group=row['group'], expected=LABELS[int(row['severity'] != 'normal')],
                 probabilities=dict(zip(LABELS, prob.tolist())))
            for row, prob in zip((r for r in rows if r['split'] == 'test'), probs)
        ])
        torch.save(dict(backbone='mobilenet_v3_large', weights=weights.name, labels=LABELS,
                        state_dict=head.state_dict()), run / f'{kind}.pt')
        (run / f'{kind}_test.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(kind, {k:v for k,v in report.items() if k != 'predictions'}, flush=True)
    print(run)


if __name__ == '__main__':
    main()
