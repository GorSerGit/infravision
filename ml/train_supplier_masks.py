import csv,json
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageEnhance, ImageOps
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large
from ultralytics import YOLO

from train_supplier_mobilenet import ROOT, LABELS

def main():
    from datetime import datetime
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    weights=MobileNet_V3_Large_Weights.DEFAULT
    transform=weights.transforms()
    model=mobilenet_v3_large(weights=weights).to(device).eval()
    detector=YOLO(ROOT/'models/segmentation/cabinet-seg.pt')
    run=ROOT/'runs'/('supplier_masks_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True)
    for kind in ('tksh','rq'):
        data=ROOT/'data/annotated/supplier_dss'/kind
        dest=run/kind
        dest.mkdir()
        rows=[]
        for name in ('annotations.csv','test.csv'):
            with (data/name).open(encoding='utf8',newline='') as f:
                rows.extend(csv.DictReader(f))
        feats={s:[] for s in ('train','val','test')}
        labels={s:[] for s in feats}
        info=[]
        accepted=[]
        for row in rows:
            split=row['split']
            target=int(row['severity']!='normal')
            result=dict(group=row['group'],split=split,expected=LABELS[target],prediction=None)
            info.append(result)
            with Image.open(data/row['image']) as src:
                im=ImageOps.exif_transpose(src).convert('RGB')
            pred=detector.predict(im,conf=.25,device=device,verbose=False)[0]
            polygons=[] if pred.masks is None else [p for p in pred.masks.xy if len(p)>=3]
            result['masks']=len(polygons)
            if len(polygons)!=1:
                continue
            points=polygons[0]
            x0,y0=points.min(axis=0)
            x1,y1=points.max(axis=0)
            dx,dy=.05*(x1-x0),.05*(y1-y0)
            box=(max(0,int(x0-dx)),max(0,int(y0-dy)),min(im.width,round(x1+dx)),min(im.height,round(y1+dy)))
            if box[2]<=box[0] or box[3]<=box[1]:
                continue
            crop=im.crop(box)
            crop.save(dest/row['image'],quality=92)
            result['crop']=row['image']
            images=[crop]
            if split=='train':
                images.extend([ImageOps.mirror(crop),ImageEnhance.Brightness(crop).enhance(.88),
                               ImageEnhance.Contrast(crop).enhance(1.12)])
            feats[split].extend(transform(img) for img in images)
            labels[split].extend([target]*len(images))
            if split=='test':
                accepted.append(result)
        coverage=Counter((x['split'],x['expected'],bool(x.get('crop'))) for x in info)
        print(kind,dict(coverage),flush=True)
        if set(labels['train'])!={0,1}:
            report=dict(kind=kind,error='Both classes needed after segmentation',frames=info)
        else:
            x={}
            with torch.no_grad():
                for split, inputs in feats.items():
                    if inputs:
                        x[split]=torch.cat([model.avgpool(model.features(batch.to(device))).flatten(1).cpu()
                                            for batch in torch.stack(inputs).split(8)])
                        x[split]=torch.nn.functional.normalize(x[split])
            y=torch.tensor(labels['train'])
            head=torch.nn.Linear(x['train'].shape[1],2)
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)
            optimizer=torch.optim.LBFGS(head.parameters(),max_iter=80,line_search_fn='strong_wolfe')
            penalty=y.bincount().float().reciprocal()
            def closure():
                optimizer.zero_grad()
                loss=torch.nn.functional.cross_entropy(head(x['train']),y,weight=penalty)
                loss=loss+.1*head.weight.square().sum()
                loss.backward()
                return loss
            optimizer.step(closure)
            torch.save(dict(backbone='mobilenet_v3_large',weights=weights.name,labels=LABELS,
                            state_dict=head.state_dict()),dest/'best.pt')
            if 'test' in x:
                for result,p in zip(accepted,head(x['test']).detach().softmax(1)):
                    result['prediction']=LABELS[p.argmax().item()]
                    result['probabilities']=dict(zip(LABELS,p.tolist()))
            test=[r for r in info if r['split']=='test']
            counts={label:dict(total=sum(r['expected']==label for r in test),
                                correct=sum(r['expected']==label==r['prediction'] for r in test))
                    for label in LABELS}
            correct=sum(c['correct'] for c in counts.values())
            bal=sum(c['correct']/c['total'] for c in counts.values())/2
            report=dict(kind=kind,test_size=len(test),segmented=len(accepted),correct=correct,
                        balanced_accuracy=bal,per_class=counts,frames=info)
            print({k:v for k,v in report.items() if k!='frames'},flush=True)
        (run/f'{kind}_test.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(run,flush=True)

if __name__=='__main__':
    main()
