import argparse
import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps
import torch
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from train_supplier_mobilenet import LABELS, ROOT, metrics
from train_supplier_grounded import padded

DATA = ROOT / 'data/annotated/supplier_grounded_crops'
PROMPT = 'electrical junction box.'
DEFECTS = {
    'coating': ('Повреждение лакокрасочного покрытия', 'Проверить покрытие корпуса и признаки коррозии.'),
    'mechanical': ('Механическое повреждение', 'Проверить корпус, дверь и узлы крепления.'),
}
STATE_THRESHOLD = .60


def read_image(path):
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert('RGB')


def crop_file(candidate):
    return DATA / 'candidates' / candidate['file']


def zoom(image, scale, rng):
    width, height = image.size
    scaled_width, scaled_height = max(1, round(width * scale)), max(1, round(height * scale))
    resized = image.resize((scaled_width, scaled_height), Image.Resampling.LANCZOS)
    offset_x = round((width - scaled_width) * rng.uniform(.25, .75))
    offset_y = round((height - scaled_height) * rng.uniform(.25, .75))
    canvas = Image.new('RGB', image.size, (123, 117, 104))
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def augment(image, rng):
    variants = [image, ImageOps.mirror(image), ImageEnhance.Brightness(image).enhance(.88),
                ImageEnhance.Contrast(image).enhance(1.12)]
    for interval in ((.88, .97), (.90, .98), (1.03, 1.14), (1.04, 1.16)):
        sample = zoom(image, rng.uniform(*interval), rng)
        if rng.random() < .5:
            sample = ImageOps.mirror(sample)
        variants.append(ImageEnhance.Brightness(sample).enhance(rng.uniform(.90, 1.10)))
    return variants


class Encoder:
    def __init__(self):
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2
        self.transform = weights.transforms()
        self.model = mobilenet_v3_large(weights=weights).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, images, square=False):
        if not images:
            return torch.empty(0, 960)
        inputs = [self.transform(padded(img) if square else img) for img in images]
        encoded = []
        for batch in torch.stack(inputs).split(8):
            maps = self.model.features(batch.to(self.device))
            encoded.append(self.model.avgpool(maps).flatten(1).cpu())
        return torch.nn.functional.normalize(torch.cat(encoded))


def fit_state(train, target, val, expected):
    penalty = target.bincount().float().reciprocal()
    fits = []
    for regularization in (.001, .01, .1):
        head = torch.nn.Linear(train.shape[1], 2)
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
        optim = torch.optim.LBFGS(head.parameters(), max_iter=80, line_search_fn='strong_wolfe')

        def closure():
            optim.zero_grad()
            loss = torch.nn.functional.cross_entropy(head(train), target, weight=penalty)
            loss = loss + regularization * head.weight.square().sum()
            loss.backward()
            return loss

        optim.step(closure)
        scores = metrics(expected, head(val).argmax(1).tolist())
        fits.append((scores['macro_f1'], scores['balanced_accuracy'], regularization, head))
    return max(fits, key=lambda fit: fit[:3])


def retrieve(feature, embeddings, examples):
    if feature is None:
        return [], None
    scores = embeddings @ feature
    matches = []
    seen_groups = set()
    for index in scores.argsort(descending=True).tolist():
        sample = examples[index]
        if sample['group'] in seen_groups:
            continue
        seen_groups.add(sample['group'])
        matches.append(dict(sample, cosine_similarity=float(scores[index])))
        if len(matches) == 3:
            break
    kinds = {row['defect'] for row in matches}
    suggestion = next(iter(kinds)) if len(matches) == 3 and len(kinds) == 1 else None
    return matches, suggestion


def advise(prob, feature, bank, examples):
    if prob is None:
        return dict(state='review', status=1, probabilities={}, defect_hint=None, examples=[],
                    recommendation='Объект не выделен. Проверить исходное фото.')
    scores = dict(zip(LABELS, prob))
    predicted = max(scores, key=scores.get)
    if predicted == 'normal' and scores[predicted] >= STATE_THRESHOLD:
        return dict(state='normal', status=0, probabilities=scores, defect_hint=None, examples=[],
                    recommendation='По фото признаки повреждения не выявлены.')
    matches, hint = retrieve(feature, bank, examples)
    if predicted != 'damaged':
        hint = None
    recommendation = DEFECTS[hint][1] if hint else 'Проверить объект вручную. Тип повреждения не определён.'
    return dict(state='damaged' if predicted == 'damaged' and scores[predicted] >= STATE_THRESHOLD else 'review',
                status=1, probabilities=scores, defect_hint=hint,
                defect_label=DEFECTS[hint][0] if hint else None, examples=matches, recommendation=recommendation)


def candidate(row, index):
    if index is None or index >= len(row['candidates']):
        return None
    return row['candidates'][index]


def load_training_rows(include_supplement=True):
    rows = json.loads((DATA/'candidates.json').read_text(encoding='utf8'))
    reviewed = json.loads((DATA/'review.json').read_text(encoding='utf8'))
    manifest = DATA/'supplement_review.json'
    if not include_supplement or not manifest.exists():
        return rows, reviewed

    supplement = [row for row in json.loads(manifest.read_text(encoding='utf8'))
                  if row['split'] == 'train']
    original = {row['id']: row for row in rows}
    heldout_groups = {row['group'] for row in rows if row['split'] != 'train'}
    replaced = set()
    for row in supplement:
        ident = row['id']
        if row.get('manual_review') is not True or ident in original or str(ident) in reviewed:
            raise ValueError(f'Invalid or duplicate supplement record: {ident}')
        if row['group'] in heldout_groups:
            raise ValueError(f'Supplement group overlaps validation or test: {row["group"]}')
        approved = candidate(row, 0)
        if approved is None or not crop_file(approved).is_file() or not Path(row['source']).is_file():
            raise FileNotFoundError(f'Missing manually reviewed image or crop: {ident}')
        predecessor = row.get('supersedes_id')
        if predecessor is not None:
            previous = original.get(predecessor)
            if (previous is None or previous['split'] != 'train' or previous['kind'] != row['kind']
                    or previous['group'] != row['group'] or previous['severity'] != row['severity']
                    or predecessor in replaced):
                raise ValueError(f'Invalid training image replacement: {ident}')
            replaced.add(predecessor)
        reviewed[str(ident)] = 0
    return [row for row in rows if row['id'] not in replaced] + supplement, reviewed


def train(include_supplement=True):
    encoder = Encoder()
    rows, reviewed = load_training_rows(include_supplement)
    run = ROOT/'runs'/('supplier_recommendations_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True)
    for kind in ('tksh', 'rq'):
        is_crop = kind == 'tksh'
        subset = [r for r in rows if r['kind'] == kind]
        images, targets = {s:[] for s in ('train','val')}, {s:[] for s in ('train','val')}
        index_images, index_rows = [], []
        rng = random.Random(42)
        counts = Counter()
        for row in subset:
            split = row['split']
            if split == 'test':
                continue
            approved = candidate(row, reviewed.get(str(row['id'])))
            if approved and split == 'train' and row['severity'] in DEFECTS:
                index_images.append(read_image(crop_file(approved)))
                index_rows.append(dict(group=row['group'], defect=row['severity'],
                                       description=row['description'], file=approved['file']))
            if is_crop and not approved:
                continue
            if kind == 'rq' and row['id'] in (48, 52, 53):
                # Avoid probable repeated views across the existing evaluation splits.
                continue
            use_crop = is_crop or row.get('state_input') == 'crop'
            source = read_image(crop_file(approved) if use_crop else row['source'])
            variants = augment(source, rng) if split == 'train' else [source]
            images[split].append(encoder(variants, square=is_crop))
            targets[split].extend([int(row['severity'] != 'normal')] * len(variants))
            counts[split,'original'] += 1
            counts[split,'examples'] += len(variants)

        if any(set(y) != {0, 1} for y in targets.values()):
            raise ValueError(f'{kind}: train and validation need both states')
        if len({sample['defect'] for sample in index_rows}) != 2:
            raise ValueError(f'{kind}: both defect groups are required in the index')
        features = {s:torch.cat(batches) for s,batches in images.items()}
        f1, balanced, regularization, head = fit_state(features['train'],torch.tensor(targets['train']),
                                                       features['val'],targets['val'])
        bank = encoder(index_images, square=True)
        checkpoint = dict(kind=kind, encoder='mobilenet_v3_large', pretrained='IMAGENET1K_V2',
                          state_dict=head.state_dict(), bank=bank, examples=index_rows)
        torch.save(checkpoint, run/f'{kind}.pt')
        results = []
        for row in (r for r in subset if r['split'] == 'test'):
            found = candidate(row, 0)
            crop = read_image(crop_file(found)) if found else None
            crop_feature = encoder([crop], square=True)[0] if crop else None
            state_feature = crop_feature if is_crop else encoder([read_image(row['source'])])[0]
            prob = head(state_feature).detach().softmax(0).tolist() if state_feature is not None else None
            detail = advise(prob, crop_feature, bank, index_rows)
            # Evaluate retrieval separately from the state gate on known damaged test photos.
            _, isolated_hint = retrieve(crop_feature, bank, index_rows)
            results.append(dict(group=row['group'], expected=row['severity'], result=detail,
                                retrieval_hint=isolated_hint))
        state_metrics = None
        if all(row['result']['probabilities'] for row in results):
            actual = [int(row['expected'] != 'normal') for row in results]
            predicted = [int(row['result']['probabilities']['damaged'] >
                             row['result']['probabilities']['normal']) for row in results]
            state_metrics = metrics(actual,predicted)
        by_defect = {}
        for defect in DEFECTS:
            rows_for_defect = [r for r in results if r['expected'] == defect]
            by_defect[defect] = dict(total=len(rows_for_defect),
                                    attempted=sum(bool(r['retrieval_hint']) for r in rows_for_defect),
                                    correct=sum(r['retrieval_hint']==defect for r in rows_for_defect),
                                    correct_after_state_gate=sum(r['result']['defect_hint']==defect
                                                                 for r in rows_for_defect))
        report = dict(kind=kind, original_train=counts['train','original'],
                      augmented_train=counts['train','examples'], validation=counts['val','original'],
                      validation_macro_f1=f1, validation_balanced_accuracy=balanced, regularization=regularization,
                      reference_counts=dict(Counter(r['defect'] for r in index_rows)),
                      state_top1_metrics=state_metrics, defect_retrieval=by_defect, test=results)
        (run/f'{kind}_test.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
        print(json.dumps({k:v for k,v in report.items() if k!='test'},ensure_ascii=False),flush=True)
    print(run,flush=True)


def localize(image, device):
    from propose_masks import GroundedSegmenter
    segmenter = GroundedSegmenter('0' if device.startswith('cuda') else 'cpu')
    proposals = sorted(segmenter.predict(image,PROMPT),key=lambda item:item['confidence'],reverse=True)
    for proposal in proposals:
        points = proposal['mask_polygon_xy']
        if len(points) < 3:
            continue
        xs, ys = zip(*points)
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        dx, dy = .05*(x1-x0), .05*(y1-y0)
        box = (max(0,int(x0-dx)),max(0,int(y0-dy)),
               min(image.width,round(x1+dx)),min(image.height,round(y1+dy)))
        if box[0]<box[2] and box[1]<box[3]:
            return image.crop(box),box
    return None,None


def predict(args):
    checkpoint = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    kind = checkpoint['kind']
    encoder=Encoder()
    image=read_image(args.image)
    crop,box=localize(image,encoder.device)
    crop_feature=encoder([crop],square=True)[0] if crop else None
    feature=crop_feature if kind=='tksh' else encoder([image])[0]
    head=torch.nn.Linear(checkpoint['state_dict']['weight'].shape[1],2)
    head.load_state_dict(checkpoint['state_dict'])
    prob=head(feature).detach().softmax(0).tolist() if feature is not None else None
    result=advise(prob,crop_feature,checkpoint['bank'],checkpoint['examples'])
    print(json.dumps(dict(kind=kind,crop_box=box,**result),ensure_ascii=False,indent=2))


def main():
    parser=argparse.ArgumentParser()
    commands=parser.add_subparsers(dest='command',required=True)
    training = commands.add_parser('train')
    training.add_argument('--supplier-only', action='store_true')
    inference=commands.add_parser('predict')
    inference.add_argument('image',type=Path)
    inference.add_argument('--checkpoint',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='train':
        train(include_supplement=not args.supplier_only)
    else:
        predict(args)


if __name__=='__main__':
    main()
