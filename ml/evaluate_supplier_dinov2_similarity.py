from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import random

from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch.nn import functional as F
from torchvision import transforms as T
from transformers import Dinov2Model

from supplier_recommendation import DATA, DEFECTS, ROOT, Encoder, candidate, crop_file, load_training_rows, read_image
from train_supplier_grounded import padded

MODEL = ROOT / 'models' / 'dinov2-small'
METHODS = {
    'mobilenet_global': 0.,
    'dinov2_global': 0.,
    'dinov2_region': 1.,
    'dinov2_hybrid': .60,
}
CONDITIONS = ('lighting', 'blur', 'jpeg', 'combined')


class DinoFeatures:
    def __init__(self):
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.net = Dinov2Model.from_pretrained(MODEL,local_files_only=True).to(self.device).eval()
        self.transform = T.Compose([T.Resize((224,224),antialias=True),T.ToTensor(),
                                    T.Normalize((.485,.456,.406),(.229,.224,.225))])

    @torch.inference_mode()
    def __call__(self, images):
        inputs=torch.stack([self.transform(padded(im)) for im in images])
        out=[]
        for x in inputs.split(12):
            encoded=self.net(x.to(self.device)).last_hidden_state.cpu()
            global_vectors=F.normalize(encoded[:,0,:],dim=-1)
            grid=encoded[:,1:,:].reshape(len(x),16,16,-1)
            out.extend(zip(global_vectors,grid,strict=True))
        return out


def grid_valid(size):
    w,h=size
    side=max(w,h)
    x=(torch.arange(16)+.5)/16
    gx=(x-(side-w)/(2*side)).div(w/side)
    gy=(x-(side-h)/(2*side)).div(h/side)
    valid=(gy[:,None]>=0)&(gy[:,None]<=1)&(gx[None,:]>=0)&(gx[None,:]<=1)
    return valid,gx,gy


def roi_features(tokens, size, box):
    valid,x,y=grid_valid(size)
    preview_w,preview_h,left,top,right,bottom=box
    selection=valid & (x[None,:]>=left/preview_w) & (x[None,:]<=right/preview_w)
    selection &= (y[:,None]>=top/preview_h) & (y[:,None]<=bottom/preview_h)
    if not selection.any():
        raise ValueError(f'Reference region does not contain an image patch: {box}')
    return F.normalize(tokens[selection].mean(0),dim=0)


def windows(tokens,size):
    valid,_,_=grid_valid(size)
    tensor=tokens.permute(2,0,1).unsqueeze(0)
    mask=valid.float()[None,None]
    chunks=[]
    for width in (3,5,7,9):
        occupancy=F.avg_pool2d(mask,width,stride=2)[0,0].flatten()
        means=F.avg_pool2d(tensor,width,stride=2)[0].flatten(1).T
        chunks.append(means[occupancy >= .85])
    x=torch.cat(chunks)
    return F.normalize(x if len(x) else tokens[valid].mean(dim=0,keepdim=True),dim=1)


def distort(image,condition,rng):
    if condition in ('lighting','combined'):
        image=ImageEnhance.Brightness(image).enhance(rng.uniform(.86,1.14))
        image=ImageEnhance.Contrast(image).enhance(rng.uniform(.90,1.10))
    if condition in ('blur','combined'):
        image=image.copy()
        image.thumbnail((448,448),Image.Resampling.LANCZOS)
        image=image.filter(ImageFilter.GaussianBlur(rng.uniform(.45,1.25)))
    if condition in ('jpeg','combined'):
        blob=BytesIO()
        image.save(blob,format='JPEG',quality=rng.randrange(67,91))
        with Image.open(blob) as decoded:
            image=decoded.convert('RGB')
    return image


def rank_scores(scores,refs):
    answer=[]
    groups=set()
    for index in scores.argsort(descending=True).tolist():
        row=refs[index]
        if row['group'] in groups:
            continue
        groups.add(row['group'])
        answer.append({**row,'score':float(scores[index])})
    return answer


def evaluate(rows,queries,bank,method):
    records=[]
    for row,features in zip(rows,queries,strict=True):
        mobile,global_feature,local=features
        ref=bank[row['kind']]
        if method=='mobilenet_global':
            scores=ref['mobile']@mobile
        else:
            weight=METHODS[method]
            base=ref['image_vectors']@global_feature
            scores=base
            if weight:
                best_local=(local@ref['roi'].T).max(dim=0).values
                scores=(1-weight)*base+weight*best_local
        nearest=rank_scores(scores,ref['examples'])[:3]
        votes={r['defect'] for r in nearest}
        hint=next(iter(votes)) if len(nearest)==3 and len(votes)==1 else None
        records.append(dict(kind=row['kind'],group=row['group'],expected=row['severity'],
                            condition=row.get('condition','original'),nearest=nearest,hint=hint))
    return records


def summarize(records):
    by_type={}
    for kind in DEFECTS:
        rows=[r for r in records if r['expected']==kind]
        by_type[kind]=dict(total=len(rows),
                          top1_correct=sum(r['nearest'][0]['defect']==kind for r in rows),
                          hints_correct=sum(r['hint']==kind for r in rows),
                          hints_wrong=sum(r['hint'] is not None and r['hint']!=kind for r in rows),
                          abstained=sum(r['hint'] is None for r in rows))
    answered=sum(r['hint'] is not None for r in records)
    correct=sum(r['hint']==r['expected'] for r in records)
    accuracy=sum(c['top1_correct']/c['total'] for c in by_type.values())/len(by_type)
    return dict(total=len(records),top1_correct=sum(c['top1_correct'] for c in by_type.values()),
                balanced_top1_accuracy=accuracy,correct=correct,wrong=answered-correct,
                abstained=len(records)-answered,precision=correct/answered if answered else None,
                true_type_in_top3=sum(any(n['defect']==r['expected'] for n in r['nearest']) for r in records),
                by_type=by_type)


def run(output):
    rows,review=load_training_rows()
    annotations=json.loads((DATA/'defect_reference_regions.json').read_text(encoding='utf8'))
    encoder=DinoFeatures()
    mobile=Encoder()
    training={}
    for kind in ('tksh','rq'):
        images,refs=[],[]
        for row in rows:
            ident=str(row['id'])
            if row['kind']!=kind or row['split']!='train' or ident not in annotations:
                continue
            c=candidate(row,review.get(ident))
            if c is None or row['severity'] not in DEFECTS:
                raise ValueError(f'Invalid defect reference {ident}')
            images.append(read_image(crop_file(c)))
            refs.append(dict(id=ident,group=row['group'],defect=row['severity'],file=c['file']))
        features=encoder(images)
        training[kind]=dict(mobile=mobile(images,square=True),
                            image_vectors=torch.stack([g for g,_ in features]),
                            roi=torch.stack([roi_features(feature[1],im.size,annotations[r['id']])
                                             for im,feature,r in zip(images,features,refs,strict=True)]),
                            examples=refs)

    queries={}
    rng=random.Random(20261126)
    for split in ('val','test','stress'):
        sample_rows=[row for row in rows if row['split']==('test' if split=='stress' else split)
                     and row['severity'] in DEFECTS and not (split=='val' and row['id']==53)]
        ids, images = [],[]
        for i,row in enumerate(sample_rows):
            c=candidate(row,0)
            if c is None:
                raise ValueError(f'Missing automatic crop for {row["id"]}')
            original=read_image(crop_file(c))
            if split!='stress':
                ids.append(row)
                images.append(original)
                continue
            original.thumbnail((1200,1200),Image.Resampling.LANCZOS)
            limit,extra=divmod(100,len(sample_rows))
            for j in range(limit+int(i<extra)):
                condition=CONDITIONS[(i+j)%4]
                images.append(distort(original,condition,rng))
                ids.append(dict(row,condition=condition))
        dense=encoder(images)
        pooled=mobile(images,square=True)
        features=[(m,g,windows(h,im.size)) for m,(g,h),im in zip(pooled,dense,images,strict=True)]
        queries[split]=ids,features
        print(split,len(ids),flush=True)

    report=dict(bank={kind:dict(Counter(r['defect'] for r in items['examples']))
                      for kind,items in training.items()},methods={})
    for method in METHODS:
        results={}
        for split,(items,features) in queries.items():
            per_frame=evaluate(items,features,training,method)
            results[split]=dict(**summarize(per_frame),frames=per_frame)
            print(method,split,{k:v for k,v in results[split].items() if k!='frames'},flush=True)
        report['methods'][method]=results

    def validation_rating(method):
        score=report['methods'][method]['val']
        return score['correct']-2*score['wrong'],score['balanced_top1_accuracy']

    report['selected_on_validation']=max(METHODS,key=validation_rating)
    Path(output).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('selected',report['selected_on_validation'],flush=True)


if __name__=='__main__':
    import sys
    run(sys.argv[1])
