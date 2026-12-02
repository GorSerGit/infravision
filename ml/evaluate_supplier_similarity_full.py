from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import random

from PIL import Image, ImageEnhance, ImageFilter
import torch

from prepare_supplier_synthetic_masks import EXPERIMENT
from supplier_recommendation import DATA, DEFECTS, ROOT, Encoder, advise, candidate, crop_file
from supplier_recommendation import load_training_rows, read_image, retrieve

CONDITIONS=('lighting','blur','jpeg','combined')


def distort(im, condition, rng):
    if condition in ('lighting','combined'):
        im=ImageEnhance.Brightness(im).enhance(rng.uniform(.86,1.14))
        im=ImageEnhance.Contrast(im).enhance(rng.uniform(.90,1.10))
    if condition in ('blur','combined'):
        im=im.copy()
        im.thumbnail((448,448),Image.Resampling.LANCZOS)
        im=im.filter(ImageFilter.GaussianBlur(rng.uniform(.45,1.25)))
    if condition in ('jpeg','combined'):
        stream=BytesIO()
        im.save(stream,format='JPEG',quality=rng.randrange(67,91))
        with Image.open(stream) as photo:
            im=photo.convert('RGB')
    return im


def summarize(results):
    if not results:
        return {}
    n=len(results)
    attempted=sum(r['hint'] is not None for r in results)
    correct=sum(r['hint']==r['state_expected'] for r in results)
    counts=Counter((r['state_expected'],r['hint'] or 'abstain') for r in results)
    families={}
    for key in DEFECTS:
        total=sum(r['state_expected']==key for r in results)
        found=sum(r['hint']==key for r in results)
        tp=counts[key,key]
        families[key]=dict(total=total,hints_correct=tp,
                           top1_correct=sum(r['state_expected']==key==r['nearest'] for r in results),
                           recall=tp/total if total else None,precision=tp/found if found else None,
                           confusion={k:counts[key,k] for k in (*DEFECTS,'abstain')})
    return dict(total=n,top1_correct=sum(r['nearest']==r['state_expected'] for r in results),
                recall_at_3=sum(any(m['defect']==r['state_expected'] for m in r['neighbors']) for r in results)/n,
                hints=attempted,correct=correct,wrong=attempted-correct,abstained=n-attempted,
                coverage=attempted/n,precision=correct/attempted if attempted else None,by_type=families)


def main():
    run=Path((EXPERIMENT/'last_run.txt').read_text(encoding='utf8').strip())
    rows,review=load_training_rows()
    heldout={r['group'] for r in rows if r['split']!='train'}
    encoder=Encoder()
    expanded={}
    old={}
    state_outputs={}
    originals=[]
    stress=[]
    randomizer=random.Random(20261126)
    old_run=ROOT/'runs/supplier_recommendations_20261126_104743_796784'
    for kind in ('tksh','rq'):
        samples=[]
        refs=[]
        for row in rows:
            if row['kind']!=kind or row['split']!='train' or row['severity'] not in DEFECTS:
                continue
            crop=candidate(row,review.get(str(row['id'])))
            if crop:
                if row['group'] in heldout:
                    raise ValueError(f'Reference group overlaps test: {row["group"]}')
                samples.append(read_image(crop_file(crop)))
                refs.append(dict(group=row['group'],defect=row['severity'],description=row['description'],
                                 file=crop['file']))
        expanded[kind]=dict(bank=encoder(samples,square=True),examples=refs)
        old[kind]=torch.load(old_run/f'{kind}.pt',map_location='cpu',weights_only=True)
        state_outputs[kind]=json.loads((run/f'{kind}_test.json').read_text(encoding='utf8'))['experiments']

    testing=[r for r in rows if r['split']=='test']
    damaged=[r for r in testing if r['severity'] in DEFECTS]
    assert len(testing)==13 and len(damaged)==9
    damaged_id={r['id']:i for i,r in enumerate(damaged)}
    for r in testing:
        crop=candidate(r,0)
        if crop is None:
            originals.append((r,None))
            continue
        raw=read_image(crop_file(crop))
        if r['id'] in damaged_id:
            index=damaged_id[r['id']]
            count=100//len(damaged)+int(index<100%len(damaged))
            conditions=[CONDITIONS[(index+j)%4] for j in range(count)]
            downscaled=raw.copy()
            downscaled.thumbnail((1200,1200),Image.Resampling.LANCZOS)
            variants=[distort(downscaled,name,randomizer) for name in conditions]
        else:
            variants,conditions=[],[]
        features=encoder([raw,*variants],square=True)
        originals.append((r,features[0]))
        stress.extend((r,name,f) for name,f in zip(conditions,features[1:],strict=True))
    assert len(stress)==100

    report=dict(real_photos=13,real_defect_photos=9,augmented_defect_crops=len(stress),banks={},full_pipeline={})
    for bank_name,bank in [('original_references',old),('expanded_real_references',expanded)]:
        def query(row,feature,condition):
            selected=bank[row['kind']]
            matches,hint=retrieve(feature,selected['bank'],selected['examples'])
            return dict(kind=row['kind'],group=row['group'],state_expected=row['severity'],
                        condition=condition,hint=hint,nearest=matches[0]['defect'] if matches else None,
                        neighbors=matches)
        raw=[query(r,f,'original') for r,f in originals if r['severity'] in DEFECTS]
        variants=[query(r,f,condition) for r,condition,f in stress]
        report['banks'][bank_name]=dict(reference_counts={kind:dict(Counter(x['defect'] for x in v['examples']))
                                                          for kind,v in bank.items()},
                                        originals=summarize(raw),stress=summarize(variants),
                                        by_condition={condition:summarize([r for r in variants if r['condition']==condition])
                                                      for condition in CONDITIONS},
                                        originals_detail=raw,stress_detail=variants)
        for kind in ('tksh','rq'):
            for arm,classification in state_outputs[kind].items():
                if bank_name=='original_references' and arm!='baseline':
                    continue
                known={r['group']:r for r in classification['predictions']}
                selected=bank[kind]
                evaluated=[]
                for r,f in originals:
                    if r['kind']!=kind:
                        continue
                    p=known.get(r['group'])
                    probabilities=None if p is None else [1-p['damaged_score'],p['damaged_score']]
                    prediction=advise(probabilities,f,selected['bank'],selected['examples'])
                    evaluated.append(dict(group=r['group'],expected=r['severity'],result=prediction))
                suggestions=sum(bool(r['result']['defect_hint']) for r in evaluated)
                correct=sum(r['expected']==r['result']['defect_hint'] for r in evaluated)
                report['full_pipeline'][f'{bank_name}/{kind}/{arm}']=dict(
                    frames=len(evaluated),suggestions=suggestions,correct=correct,
                    wrong=suggestions-correct,
                    false_normal_hints=sum(r['expected']=='normal' and bool(r['result']['defect_hint']) for r in evaluated),
                    manual_review=sum(r['result']['state']=='review' for r in evaluated),details=evaluated)
    export=run/'supplier_similarity_full.json'
    export.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    for key,summary in report['banks'].items():
        print(key,summary['reference_counts'])
        for field in ('originals','stress'):
            print(field,json.dumps(summary[field]))
    for key,values in report['full_pipeline'].items():
        print(key,{k:v for k,v in values.items() if k!='details'})
    print(export)


if __name__=='__main__':
    main()
