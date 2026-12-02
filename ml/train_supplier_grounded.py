import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps, ImageEnhance
import torch
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from train_supplier_mobilenet import LABELS, ROOT, metrics

DATA = ROOT / 'data/annotated/supplier_grounded_crops'


def padded(image):
    side = max(image.size)
    return ImageOps.pad(image, (side, side), color=(123, 117, 104))


def main():
    torch.manual_seed(42)
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    weights=MobileNet_V3_Large_Weights.DEFAULT
    transform=weights.transforms()
    backbone=mobilenet_v3_large(weights=weights).to(device).eval()
    rows=json.loads((DATA/'candidates.json').read_text(encoding='utf8'))
    decisions=json.loads((DATA/'review.json').read_text(encoding='utf8'))
    run=ROOT/'runs'/('supplier_grounded_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True)

    def load(candidate, variants=False):
        with Image.open(DATA/'candidates'/candidate['file']) as im:
            source=im.convert('RGB')
        images=[source]
        if variants:
            images.extend([ImageOps.mirror(source),ImageEnhance.Brightness(source).enhance(.88),
                           ImageEnhance.Contrast(source).enhance(1.12)])
        return [transform(padded(image)) for image in images]

    @torch.no_grad()
    def encode(images):
        if not images:
            return torch.empty((0,960))
        chunks=(backbone.avgpool(backbone.features(x.to(device))).flatten(1).cpu()
                for x in torch.stack(images).split(8))
        return torch.nn.functional.normalize(torch.cat(list(chunks)))

    for kind in ('tksh','rq'):
        per_type=[r for r in rows if r['kind']==kind]
        tensors={s:[] for s in ('train','val')}
        labels={s:[] for s in tensors}
        base=Counter()
        for row in per_type:
            split=row['split']
            index=decisions.get(str(row['id']))
            if split=='test' or index is None:
                continue
            target=int(row['severity']!='normal')
            images=load(row['candidates'][index],variants=split=='train')
            tensors[split].extend(images)
            labels[split].extend([target]*len(images))
            base[split,LABELS[target]]+=1

        if any(set(y)!={0,1} for y in labels.values()):
            raise ValueError(f'{kind}: both classes needed in train and val: {dict(base)}')
        features={s:encode(images) for s,images in tensors.items()}
        y=torch.tensor(labels['train'])
        counts=y.bincount().float()
        penalty=counts.reciprocal()
        fits=[]
        for strength in (.001,.01,.1):
            head=torch.nn.Linear(features['train'].shape[1],2)
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)
            optimizer=torch.optim.LBFGS(head.parameters(),max_iter=80,line_search_fn='strong_wolfe')

            def closure():
                optimizer.zero_grad()
                loss=torch.nn.functional.cross_entropy(head(features['train']),y,weight=penalty)
                loss=loss+strength*head.weight.square().sum()
                loss.backward()
                return loss

            optimizer.step(closure)
            val=metrics(labels['val'],head(features['val']).argmax(1).tolist())
            fits.append((val['macro_f1'],val['balanced_accuracy'],strength,head))
        _,_,strength,head=max(fits,key=lambda z:z[:3])
        torch.save(dict(backbone='mobilenet_v3_large',weights=weights.name,labels=LABELS,
                        pad_color=(123,117,104),state_dict=head.state_dict()),run/f'{kind}.pt')

        report=dict(kind=kind,train_originals=sum(base['train',label] for label in LABELS),
                    train_examples=len(y),validation_originals=len(labels['val']),
                    regularization=strength,experiments={})
        test=[r for r in per_type if r['split']=='test']
        for mode in ('reviewed_crop','highest_score_crop'):
            images=[]
            predictions=[]
            for row in test:
                target=LABELS[int(row['severity']!='normal')]
                index=decisions.get(str(row['id'])) if mode=='reviewed_crop' else (0 if row['candidates'] else None)
                if index is not None:
                    images.extend(load(row['candidates'][index]))
                predictions.append(dict(group=row['group'],expected=target,candidate=index,prediction=None))
            if images:
                values=iter(head(encode(images)).detach().softmax(1).tolist())
                for prediction in predictions:
                    if prediction['candidate'] is not None:
                        prob=next(values)
                        prediction['prediction']=LABELS[max(range(2),key=prob.__getitem__)]
                        prediction['probabilities']=dict(zip(LABELS,prob))
            counts={}
            f1=[]
            for label in LABELS:
                actual=sum(p['expected']==label for p in predictions)
                correct=sum(p['expected']==p['prediction']==label for p in predictions)
                reported=sum(p['prediction']==label for p in predictions)
                counts[label]={'total':actual,'correct':correct}
                f1.append(2*correct/(actual+reported))
            correct=sum(c['correct'] for c in counts.values())
            result=dict(correct=correct,total=len(test),covered=len(images),
                        balanced_accuracy=sum(c['correct']/c['total'] for c in counts.values())/2,
                        macro_f1=sum(f1)/2,by_class=counts,predictions=predictions)
            report['experiments'][mode]=result
            print(kind,mode,{k:v for k,v in result.items() if k!='predictions'},flush=True)
        (run/f'{kind}_test.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(run,flush=True)


if __name__=='__main__':
    main()
