import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent


def table(payload):
    with ZipFile(BytesIO(payload)) as book:
        strings = [''.join(n.itertext()) for n in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        sheet = ET.fromstring(book.read('xl/worksheets/sheet1.xml'))
        for row in sheet.findall('.//{*}row')[1:]:
            values = {}
            for cell in row.findall('{*}c'):
                v = cell.findtext('{*}v')
                if v is not None:
                    values[cell.attrib['r'][0]] = strings[int(v)] if cell.get('t') == 's' else v
            if 'A' in values:
                yield values['A'], values.get('B', ''), values.get('C', '')


def prepare(archives, output, binary=False, pooled=False, augment=False, auxiliary=False):
    records = []
    seen = {}
    for archive in archives:
        with ZipFile(archive) as z:
            files = {}
            for member in z.infolist():
                parts = Path(member.filename).parts
                if member.is_dir():
                    continue
                if not parts or any(p in ('..', '.') or ':' in p for p in parts) or Path(member.filename).is_absolute():
                    raise ValueError(f'Unsafe ZIP path: {member.filename}')
                target = output / 'raw' / archive.stem / Path(*parts)
                if not target.resolve().is_relative_to(output.resolve()):
                    raise ValueError(f'Unsafe ZIP path: {member.filename}')
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(member))
                files[Path(*parts)] = target
            annotated = set()
            for entry, sheet in files.items():
                if entry.suffix.lower() != '.xlsx':
                    continue
                folder = entry.parent.name
                kind = 'tksh' if 'ТКШ' in folder else 'rq' if 'РЩ' in folder else None
                state = 'mechanical' if folder.startswith('МП') else 'coating' if folder.startswith('Неудовлетворительное') else 'normal' if folder.startswith('Удовлетворительное') else None
                if kind is None or state is None:
                    raise ValueError(f'Unknown category: {folder}')
                photos = {p.stem: p for k,p in files.items() if k.parent == entry.parent and p.suffix.lower() in {'.jpg','.jpeg','.png'}}
                for photo_id, status, description in table(sheet.read_bytes()):
                    if photo_id not in photos:
                        print('Missing image:', photo_id, folder)
                        continue
                    source = photos[photo_id]
                    annotated.add(source)
                    with Image.open(source) as image:
                        image = ImageOps.exif_transpose(image).convert('RGB')
                        digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                        if digest in seen:
                            if seen[digest] != (kind,state):
                                raise ValueError(f'Conflicting labels for duplicate: {source}')
                            continue
                        seen[digest] = kind,state
                        target = output / kind / (digest + '.jpg')
                        target.parent.mkdir(parents=True, exist_ok=True)
                        image.save(target, quality=95)
                    records.append(dict(kind=kind,image=target.name,group=photo_id,severity=state,status=status,description=description,source=str(source.resolve())))
            for path in files.values():
                if path.suffix.lower() in {'.jpg','.jpeg','.png'} and path not in annotated:
                    print('Image without annotation:', path.name)
    groups = sorted({r['group'] for r in records})
    strata = {(r['kind'],r['severity']) for r in records}
    if len(strata) != 6:
        raise ValueError(f'Expected six equipment/state combinations, got {strata}')
    rng = random.Random(42)
    for _ in range(20000):
        rng.shuffle(groups)
        n = round(len(groups)*.2)
        assignment = {g: 'test' if i<n else 'val' if i<2*n else 'train' for i,g in enumerate(groups)}
        counts = Counter((r['kind'],r['severity'],assignment[r['group']]) for r in records)
        if all(counts[k,s,t]>=2 for k,s in strata for t in ('train','val','test')):
            break
    else:
        raise ValueError('Could not split all categories with at least two images per split.')
    for r in records:
        r['split'] = assignment[r['group']]
        if binary and r['severity'] != 'normal':
            r['severity'] = 'damaged'
    if auxiliary:
        reviewed = ROOT / 'data' / 'reviewed' / 'cabinet_states.csv'
        selected = {'commons_145029976', 'commons_27692063', 'cabinet_open_interior'}
        with reviewed.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                if row['group'] not in selected or row['split'] != 'train':
                    continue
                source = Path(row['image'])
                with Image.open(source) as im:
                    image = ImageOps.exif_transpose(im).convert('RGB')
                    digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                    if digest in seen:
                        continue
                    seen[digest] = ('auxiliary', 'damaged')
                    target = output / 'auxiliary' / (digest + '.jpg')
                    target.parent.mkdir(exist_ok=True)
                    image.save(target, quality=95)
                records.append(dict(kind='auxiliary', image=target.name, group=row['group'],
                                    severity='damaged', status='reviewed', description='visible corrosion or deformation',
                                    source=str(source), split='train'))
    if augment:
        from PIL import ImageEnhance

        train_counts = Counter(('joint' if pooled else row['kind'], row['severity'])
                               for row in records if row['split'] == 'train')
        for row in list(records):
            if row['split'] != 'train':
                continue
            kind = 'joint' if pooled else row['kind']
            repeats = 4 if binary and row['severity'] == 'normal' else 2
            original = output / row['kind'] / row['image']
            with Image.open(original) as im:
                variants = [
                    ImageEnhance.Brightness(im).enhance(0.88),
                    ImageEnhance.Contrast(ImageOps.mirror(im)).enhance(1.12),
                    ImageEnhance.Brightness(ImageOps.mirror(im)).enhance(1.12),
                    ImageEnhance.Contrast(im).enhance(0.88),
                ]
                for index, variant in enumerate(variants[:repeats]):
                    dest = original.with_name(f'{original.stem}_aug{index}.jpg')
                    variant.save(dest, quality=95)
                    records.append(dict(row, image=dest.name))
        print('Original training counts:', dict(train_counts), flush=True)
    if pooled:
        from shutil import copy2

        joint = output / 'joint'
        joint.mkdir(exist_ok=True)
        for row in records:
            copy2(output / row['kind'] / row['image'], joint / row['image'])
    for kind in (('joint',) if pooled else ('tksh','rq')):
        for name, is_test in [('annotations.csv',False),('test.csv',True)]:
            with (output/kind/name).open('w',encoding='utf-8',newline='') as f:
                writer=csv.DictWriter(f, fieldnames=tuple(records[0]))
                writer.writeheader()
                writer.writerows(r for r in records if (pooled or r['kind']==kind) and (r['split']=='test')==is_test)
    print(sorted(counts.items()),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archives',nargs=2,type=Path)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--augment', action='store_true')
    parser.add_argument('--auxiliary', action='store_true')
    parser.add_argument('--pooled', action='store_true')
    parser.add_argument('--binary', action='store_true')
    parser.add_argument('--epochs',type=int,default=20)
    args=parser.parse_args()
    output=ROOT/'data'/'annotated'/('supplier_dss_binary' if args.binary else 'supplier_dss')
    if args.auxiliary and not (args.pooled and args.binary):
        parser.error('--auxiliary requires --pooled --binary')
    if args.augment or args.auxiliary:
        output = output.with_name(output.name + ('_aug' if args.augment else '') + ('_aux' if args.auxiliary else ''))
    prepare(args.archives,output,args.binary,args.pooled,args.augment,args.auxiliary)
    if args.prepare_only:
        return
    from datetime import datetime
    from train_classifier import Classifier, train_classifier
    import torch
    run=ROOT/'runs'/((output.name+'_')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    for kind in (('joint',) if args.pooled else ('tksh','rq')):
        checkpoint=train_classifier(output/kind,epochs=args.epochs,batch=4,device=device,project=run,name=kind,patience=5)
        classifier=Classifier(checkpoint,device)
        results=[]
        with (output/kind/'test.csv').open(encoding='utf8',newline='') as f:
            for row in csv.DictReader(f):
                with Image.open(output/kind/row['image']) as im:
                    pred=classifier(im.convert('RGB'),top_k=3)['severity']
                results.append(dict(kind=row['kind'],group=row['group'],expected=row['severity'],prediction=pred))
        accuracy=sum(x['expected']==x['prediction']['class'] for x in results)/len(results)
        report=dict(checkpoint=str(checkpoint),accuracy=accuracy,images=len(results),predictions=results)
        (run/f'{kind}_test.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        print(kind,accuracy,len(results),flush=True)
    print(run)


if __name__=='__main__':
    main()
