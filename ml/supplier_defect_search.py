"""Evaluate and run similarity search on crops from the existing cabinet detector."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageOps
import torch
from torch.nn import functional as F

from evaluate_supplier_dinov2_similarity import (
    CONDITIONS, DinoFeatures, distort, rank_scores, roi_features, summarize, windows,
)
from supplier_recommendation import DATA, DEFECTS, Encoder, candidate, crop_file, load_training_rows, read_image


METHODS = ('mobilenet_global', 'box', 'mask', 'box_mask', 'mobile_box', 'mobile_mask', 'mobile_box_mask')
RULES = ('unanimous_3', 'margin_30', 'margin_20', 'margin_10')
KINDS = ('tksh', 'rq')
# Crop 53 is a possible second view of a test instance.
VALIDATION_EXCLUSIONS = {53}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def mask_feature(tokens, annotation_size, size, polygons):
    mask = Image.new('L', annotation_size)
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        if len(polygon) < 3 or any(not (0 <= x < mask.width and 0 <= y < mask.height) for x, y in polygon):
            raise ValueError(f'Invalid defect polygon for {annotation_size}: {polygon}')
        draw.polygon([tuple(point) for point in polygon], fill=255)
    mask = mask.resize(size, Image.Resampling.NEAREST)
    side = max(size)
    mask = ImageOps.pad(mask, (side, side), color=0).resize((224, 224), Image.Resampling.BOX)
    pixels = torch.frombuffer(bytearray(mask.tobytes()), dtype=torch.uint8).float().reshape(1, 1, 224, 224)
    coverage = F.avg_pool2d(pixels, kernel_size=14)[0, 0]
    if not coverage.any():
        raise ValueError('Empty defect mask')
    return F.normalize((tokens * coverage[..., None]).sum(dim=(0, 1)), dim=0)


@dataclass
class ReferenceBank:
    examples: list
    mobile: torch.Tensor
    box: torch.Tensor
    mask: torch.Tensor

    def without_group(self, group):
        keep = [i for i, row in enumerate(self.examples) if row['group'] != group]
        return ReferenceBank([self.examples[i] for i in keep], self.mobile[keep], self.box[keep], self.mask[keep])


def ranked_fraction(scores):
    return scores.argsort().argsort().float() / max(1, len(scores) - 1)


def similarity_scores(local, mobile, bank, method):
    if method == 'mobilenet_global':
        return bank.mobile @ mobile
    if method.endswith('box_mask'):
        # Use the same query window for the mask and its surrounding context.
        templates = (bank.box + bank.mask) / 2
    elif method.endswith('mask'):
        templates = bank.mask
    else:
        templates = bank.box
    local_scores = (local @ templates.T).max(dim=0).values
    if not method.startswith('mobile_'):
        return local_scores
    mobile_scores = bank.mobile @ mobile
    return (ranked_fraction(local_scores) + ranked_fraction(mobile_scores)) / 2


def defect_hint(ranked, rule):
    if len(ranked) < 3:
        return None
    first = ranked[0]['defect']
    if rule == 'unanimous_3':
        return first if all(r['defect'] == first for r in ranked[:3]) else None
    if ranked[1]['defect'] != first:
        return None
    competitor = next((r['score'] for r in ranked if r['defect'] != first), None)
    score_range = ranked[0]['score'] - ranked[-1]['score']
    if competitor is None or score_range <= 0:
        return None
    margin = (ranked[1]['score'] - competitor) / score_range
    return first if margin >= int(rule.rsplit('_', 1)[1]) / 100 else None


class SupplierDefectSearch:
    def __init__(self, method='box', rule='unanimous_3', *, evaluate_all=False):
        if method not in METHODS or rule not in RULES:
            raise ValueError(f'Unknown search configuration {method}/{rule}')
        self.method = method
        self.rule = rule
        self.mobile = Encoder() if evaluate_all or method.startswith('mobile') else None
        self.dino = DinoFeatures() if evaluate_all or method != 'mobilenet_global' else None
        use_box = evaluate_all or 'box' in method
        use_mask = evaluate_all or 'mask' in method
        self.rows, reviewed = load_training_rows()
        boxes = read_json(DATA / 'defect_reference_regions.json')
        polygons = read_json(DATA / 'defect_reference_polygons.json') if use_mask else {}
        if use_mask and boxes.keys() != polygons.keys():
            raise ValueError('The reference box and mask manifests must contain identical IDs')
        self.banks = {}
        self.references = []
        heldout = {row['group'] for row in self.rows if row['split'] != 'train'}
        used = set()
        for kind in KINDS:
            selected = [
                row for row in self.rows
                if row['kind'] == kind and row['split'] == 'train' and str(row['id']) in boxes
            ]
            images, examples = [], []
            for row in selected:
                ident = str(row['id'])
                crop = candidate(row, reviewed.get(ident))
                if crop is None or row['severity'] not in DEFECTS or row['group'] in heldout:
                    raise ValueError(f'Invalid reference {ident}')
                images.append(read_image(crop_file(crop)))
                examples.append(dict(id=ident, group=row['group'], defect=row['severity'],
                                     file=crop['file'], description=row['description']))
                used.add(ident)
            if not images:
                raise ValueError(f'No references for {kind}')
            self.references.extend(selected)
            mobile = self.mobile(images, square=True) if self.mobile else torch.empty(len(images), 0)
            box_features, mask_features = [], []
            if self.dino:
                dense = self.dino(images)
                for im, ref, (_, tokens) in zip(images, examples, dense, strict=True):
                    ident = ref['id']
                    if use_box:
                        box_features.append(roi_features(tokens, im.size, boxes[ident]))
                    if use_mask:
                        mask_features.append(mask_feature(tokens, tuple(boxes[ident][:2]), im.size, polygons[ident]))
            box = torch.stack(box_features) if box_features else torch.empty(len(images), 0)
            mask = torch.stack(mask_features) if mask_features else torch.empty(len(images), 0)
            self.banks[kind] = ReferenceBank(examples, mobile, box, mask)
        if used != boxes.keys():
            raise ValueError(f'Unmatched reference IDs: {sorted(boxes.keys() - used)}')

    def features(self, images):
        mobile = self.mobile(images, square=True) if self.mobile else [None] * len(images)
        local = [None] * len(images)
        if self.dino:
            local = [
                windows(tokens, im.size)
                for im, (_, tokens) in zip(images, self.dino(images), strict=True)
            ]
        return list(zip(local, mobile, strict=True))

    def search(self, image, kind, *, state_prediction='damaged'):
        """Pass an RGB cabinet crop and the existing classifier's state prediction."""
        if kind not in self.banks:
            raise ValueError(f'Unknown cabinet type {kind}')
        if state_prediction != 'damaged':
            return dict(examples=[], defect_hint=None, defect_label=None)
        local, mobile = self.features([image.convert('RGB')])[0]
        ranked = rank_scores(similarity_scores(local, mobile, self.banks[kind], self.method),
                             self.banks[kind].examples)
        hint = defect_hint(ranked, self.rule)
        return dict(examples=ranked[:3], defect_hint=hint, defect_label=DEFECTS[hint][0] if hint else None)


def make_queries(rows, stress_count=None):
    items, images = [], []
    rng = random.Random(20261126)
    for i, row in enumerate(rows):
        crop = candidate(row, 0)
        if crop is None:
            raise ValueError(f'Missing automatic crop for {row["id"]}')
        original = read_image(crop_file(crop))
        if stress_count is None:
            items.append(row)
            images.append(original)
        else:
            original.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
            limit, extra = divmod(stress_count, len(rows))
            for j in range(limit + int(i < extra)):
                condition = CONDITIONS[(i + j) % len(CONDITIONS)]
                images.append(distort(original, condition, rng))
                items.append(dict(row, condition=condition))
    return items, images


def rank_queries(search, queries, *, leave_group_out=False):
    items, images = queries
    by_method = {m: [] for m in METHODS}
    for row, (local, mobile) in zip(items, search.features(images), strict=True):
        bank = search.banks[row['kind']]
        if leave_group_out:
            bank = bank.without_group(row['group'])
        for method in METHODS:
            scores = similarity_scores(local, mobile, bank, method)
            by_method[method].append((row, rank_scores(scores, bank.examples)))
    return by_method


def measure(ranked_queries, rule):
    frames = []
    for row, ranked in ranked_queries:
        frames.append(dict(id=row['id'], kind=row['kind'], group=row['group'], expected=row['severity'],
                           condition=row.get('condition', 'original'), nearest=ranked[:3],
                           hint=defect_hint(ranked, rule)))
    return dict(**summarize(frames), frames=frames)


def utility(metrics):
    return (metrics['correct'] - 2 * metrics['wrong']) / metrics['total']


def state_prediction_test(classification_dir, ranked_queries, rule):
    known = {}
    for kind, branch in (('tksh', 'baseline'), ('rq', 'coating_only')):
        path = classification_dir / f'supplier_synthetic_masks_{kind}_test.json'
        predictions = read_json(path)['experiments'][branch]['predictions']
        known.update({(kind, record['group']): record for record in predictions})
    frames = []
    for row, ranked in ranked_queries:
        prediction = known[(row['kind'], row['group'])]
        if prediction['expected'] != row['severity']:
            raise ValueError(f'Frozen state output does not match test ID {row["id"]}')
        hint = None
        if prediction['prediction'] == 'damaged':
            hint = defect_hint(ranked, rule)
        frames.append(dict(id=row['id'], kind=row['kind'], expected=row['severity'],
                           state=prediction['prediction'], hint=hint))
    return dict(total=len(frames), correct=sum(r['hint'] == r['expected'] for r in frames),
                wrong=sum(r['hint'] is not None and r['hint'] != r['expected'] for r in frames),
                abstained=sum(r['hint'] is None for r in frames),
                false_hints_on_normal=sum(r['hint'] is not None and r['expected'] == 'normal' for r in frames),
                frames=frames)


def evaluate(output, classification_dir):
    search = SupplierDefectSearch('box', evaluate_all=True)
    val = [r for r in search.rows if r['split'] == 'val' and r['severity'] in DEFECTS
           and r['id'] not in VALIDATION_EXCLUSIONS]
    test_all = [r for r in search.rows if r['split'] == 'test']
    test = [r for r in test_all if r['severity'] in DEFECTS]
    validation = rank_queries(search, make_queries(val))
    folded = rank_queries(search, make_queries(search.references), leave_group_out=True)
    dev = {}
    for method in METHODS:
        for rule in RULES:
            heldout = measure(validation[method], rule)
            leave_group = measure(folded[method], rule)
            dev[method, rule] = dict(val=heldout, leave_group=leave_group)

    def rating(config):
        val = dev[config]['val']
        loo = dev[config]['leave_group']
        return utility(val) + utility(loo), val['balanced_top1_accuracy'] + loo['balanced_top1_accuracy']

    selected = max(dev, key=rating)
    print(f'Selected on validation and leave-one-group-out: {selected}', flush=True)
    pipeline = rank_queries(search, make_queries(test_all))
    real = {m: [item for item in ranked if item[0]['severity'] in DEFECTS]
            for m, ranked in pipeline.items()}
    stress = rank_queries(search, make_queries(test, stress_count=100))
    methods = {}
    for method in METHODS:
        rule = 'unanimous_3'
        methods[method] = dict(**dev[method, rule], test=measure(real[method], rule),
                               stress=measure(stress[method], rule),
                               pipeline=state_prediction_test(classification_dir, pipeline[method], rule))
    best_method, best_rule = selected
    best = dict(**dev[selected], test=measure(real[best_method], best_rule),
                stress=measure(stress[best_method], best_rule),
                pipeline=state_prediction_test(classification_dir, pipeline[best_method], best_rule))
    report = dict(selected_on_validation=dict(method=best_method, rule=best_rule, **best), methods=methods,
                  reference_counts={kind: len(bank.examples) for kind, bank in search.banks.items()},
                  validation_exclusions=sorted(VALIDATION_EXCLUSIONS),
                  tuning={f'{m}/{r}': dict(score=rating((m, r)), val=utility(scores['val']),
                                              leave_group=utility(scores['leave_group']))
                          for (m, r), scores in dev.items()})
    write_json(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    benchmark = commands.add_parser('evaluate')
    benchmark.add_argument('--output', type=Path, required=True)
    benchmark.add_argument('--frozen-state-reports', type=Path, required=True)
    query = commands.add_parser('search')
    query.add_argument('--crop', type=Path, required=True)
    query.add_argument('--kind', choices=KINDS, required=True)
    query.add_argument('--method', choices=METHODS, default='box')
    query.add_argument('--rule', choices=RULES, default='unanimous_3')
    args = parser.parse_args()
    if args.command == 'evaluate':
        evaluate(args.output, args.frozen_state_reports)
    else:
        engine = SupplierDefectSearch(args.method, args.rule)
        print(json.dumps(engine.search(read_image(args.crop), args.kind), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
