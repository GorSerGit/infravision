import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from supplier_recommendation import DATA, ROOT, Encoder, augment, candidate, crop_file
from supplier_recommendation import fit_state, load_training_rows, metrics, read_image

EXPERIMENT = DATA / 'synthetic_coating_experiment'

# Coordinates are measured on the manually reviewed preview for each approved crop.
# Each clean panel rectangle avoids grilles, labels, background and neighboring cabinets.
RECIPIENTS = {
    16: ((197,260), (24,142,56,221)),
    17: ((208,260), (63,129,91,200)),
    19: ((150,260), (12,146,39,208)),
    20: ((189,260), (142,67,169,125)),
    23: ((203,260), (123,151,158,220)),
    38: ((227,260), (144,170,192,228)),
    41: ((209,260), (80,132,179,193)),
    43: ((240,260), (27,179,203,222)),
    'manual-rq_green': ((201,260), (43,151,167,228)),
    'manual-rq_commons': ((146,260), (38,101,105,141)),
}

DONORS = {
    'tksh': {
        8: ((223,260), (137,166,162,193)),
        10: ((244,260), (25,66,47,163)),
        15: ((210,260), (35,61,71,82)),
    },
    'rq': {
        33: ((162,260), (97,84,137,196)),
        36: ((124,260), (56,87,110,185)),
        'manual-rq_kanazawa': ((220,260), (45,208,162,239)),
    },
}


def scale_box(box, base_size, size):
    sx, sy = [actual / preview for actual, preview in zip(size, base_size, strict=True)]
    return tuple(round(value * (sx if i % 2 == 0 else sy)) for i,value in enumerate(box))


def blend_corrosion(image, surface, donor, rng):
    x0,y0,x1,y1 = surface
    width = max(4,round((x1-x0)*rng.uniform(.45,.68)))
    height = max(4,round((y1-y0)*rng.uniform(.42,.67)))
    left,top = rng.randrange(x0,x1-width+1),rng.randrange(y0,y1-height+1)
    box = (left,top,left+width,top+height)
    background = np.asarray(image.crop(box), dtype=np.float32)
    texture = donor.resize((width,height),Image.Resampling.LANCZOS)
    if rng.random()<.5:
        texture=ImageOps.mirror(texture)
    rgb=np.asarray(texture,dtype=np.float32)
    # Isolate warm corrosion pixels from the original photo instead of painting a rectangle.
    warm=np.clip((rgb[...,0]-rgb[...,2]-12)/48,.0,1.)
    brown=np.clip((rgb[...,0]-rgb[...,1]-4)/24,.0,1.)
    ys,xs=np.ogrid[-1:1:complex(0,height),-1:1:complex(0,width)]
    rng_map=np.random.default_rng(rng.randrange(2**32))
    noise=Image.fromarray(rng_map.integers(0,256,(8,9),dtype=np.uint8))
    shape=np.asarray(noise.resize((width,height),Image.Resampling.BICUBIC),dtype=np.float32)/255
    irregular=np.clip((shape-.30)*3.6,0,1)
    feather=np.clip((1-np.maximum(abs(xs),abs(ys)))*5,0,1)
    alpha=(warm*brown*irregular*feather*rng.uniform(.73,.98))[...,None]
    if np.count_nonzero(alpha>.12)<max(3,round(width*height*.025)):
        raise ValueError(f'Donor texture has too few visibly corroded pixels in {box}')
    # Keep the illumination of the receiving metal panel.
    tone=np.clip(background.mean(axis=(0,1)).mean()/150.,.65,1.23)
    blended=np.clip(background*(1-alpha)+rgb*tone*alpha,0,255).astype(np.uint8)
    output=image.copy()
    output.paste(Image.fromarray(blended),(left,top))
    return output,box


def approved_crop(row, review):
    item=candidate(row,review.get(str(row['id'])))
    if item is None:
        raise ValueError(f'No manually reviewed crop for {row["id"]}')
    return item


def generate(rows, review):
    lookup={row['id']:row for row in rows}
    rng=random.Random(207)
    dest=EXPERIMENT/'images'
    dest.mkdir(parents=True,exist_ok=True)
    records=[]
    for ident,(preview,region) in RECIPIENTS.items():
        row=lookup[ident]
        if row['split']!='train' or row['severity']!='normal':
            raise ValueError(f'Invalid recipient {ident}')
        selected=approved_crop(row,review)
        crop=read_image(crop_file(selected))
        surface=scale_box(region,preview,crop.size)
        if row['kind']=='tksh' or row.get('state_input')=='crop':
            image=crop
        else:
            image=read_image(row['source'])
            x0,y0,x1,y1=selected['box']
            if crop.size!=(x1-x0,y1-y0):
                raise ValueError(f'Crop dimensions do not match the source box: {ident}')
            surface=(x0+surface[0],y0+surface[1],x0+surface[2],y0+surface[3])
        if row['kind']=='rq':
            # Match the visible field of the existing MobileNet preset on a rectangular image.
            side=round(min(image.size)*224/232)
            sx,sy=(image.width-side)//2,(image.height-side)//2
            surface=(max(surface[0],sx),max(surface[1],sy),
                     min(surface[2],sx+side),min(surface[3],sy+side))
        if min(surface[2]-surface[0],surface[3]-surface[1])<10:
            raise ValueError(f'Recipient region is outside the model input: {ident}')
        for index,(donor_id,(donor_preview,donor_box)) in enumerate(DONORS[row['kind']].items()):
            donor_row=lookup[donor_id]
            if donor_row['split']!='train' or donor_row['severity']!='coating':
                raise ValueError(f'Invalid donor {donor_id}')
            original=read_image(crop_file(approved_crop(donor_row,review)))
            donor=original.crop(scale_box(donor_box,donor_preview,original.size))
            edited,box=blend_corrosion(image,surface,donor,rng)
            name=f'{row["kind"]}_{row["group"]}_{index}.jpg'
            edited.save(dest/name,quality=95)
            records.append(dict(file=name,kind=row['kind'],group=row['group'],source_id=ident,
                                donor_group=donor_row['group'],donor_id=donor_id,
                                split='train',severity='coating',origin='synthetic',defect_box=box))
    (EXPERIMENT/'synthetic.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    return records


def make_preview(rows,review,records):
    lookup={row['id']:row for row in rows}
    width,height=265,185
    for kind in ('tksh','rq'):
        selected=[key for key in RECIPIENTS if lookup[key]['kind']==kind]
        sheet=Image.new('RGB',(4*width,len(selected)*height),'white')
        draw=ImageDraw.Draw(sheet)
        for index,key in enumerate(selected):
            source=lookup[key]
            crop=approved_crop(source,review)
            before=crop_file(crop) if kind=='tksh' or source.get('state_input')=='crop' else source['source']
            pictures=[read_image(before)]
            for row in (r for r in records if r['source_id']==key):
                image=read_image(EXPERIMENT/'images'/row['file'])
                x0,y0,x1,y1=row['defect_box']
                w,h=x1-x0,y1-y0
                # Show the edited patch with its surrounding enclosure.
                visible=image.crop((max(0,x0-2*w),max(0,y0-2*h),min(image.width,x1+2*w),min(image.height,y1+2*h)))
                pictures.append(visible)
            for col,image in enumerate(pictures):
                thumb=ImageOps.contain(image,(width-10,height-23))
                sheet.paste(thumb,(col*width+(width-thumb.width)//2,index*height))
                draw.text((col*width+3,index*height+height-20),
                          f'{key} {"original" if col==0 else "edit "+str(col)}',fill='black')
        sheet.save(EXPERIMENT/f'{kind}_review.jpg',quality=93)


def compact(image):
    image.thumbnail((1600,1600),Image.Resampling.LANCZOS)
    return image


def train_pair(rows,review,synthetic,approved,*,dataset=EXPERIMENT,compare_mechanical=False,
               run_prefix='supplier_coating_ab_'):
    encoder=Encoder()
    run=ROOT/'runs'/(run_prefix+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True)
    for kind in ('tksh','rq'):
        split_features={key:[] for key in ('train','val','test')}
        labels={key:[] for key in split_features}
        real_expected=[]
        rng=random.Random(42)
        for row in rows:
            if row['kind']!=kind:
                continue
            split=row['split']
            if kind=='rq' and row['id'] in (48,52,53) and split!='test':
                continue
            selection=candidate(row,0 if split=='test' else review.get(str(row['id'])))
            use_crop=kind=='tksh' or row.get('state_input')=='crop'
            if use_crop and selection is None:
                continue
            image=compact(read_image(crop_file(selection) if use_crop else row['source']))
            pics=augment(image,rng) if split=='train' else [image]
            split_features[split].append(encoder(pics,square=kind=='tksh'))
            labels[split].extend([int(row['severity']!='normal')]*len(pics))
            if split=='test':
                real_expected.append((row['group'],row['severity']))
        X={split:torch.cat(values) for split,values in split_features.items()}
        included=[r for r in synthetic if r['kind']==kind and r['file'] in approved]
        if not included:
            raise ValueError(f'No approved synthetic images for {kind}')
        synth_features=encoder([compact(read_image(dataset/'images'/Path(r['file']).name)) for r in included],
                               square=kind=='tksh')
        report=dict(kind=kind,train_real_augmented=len(labels['train']),new_synthetic=len(included),
                    distinct_synthetic_source_groups=len({r['group'] for r in included}),experiments={})
        experiments=[('baseline',[])]
        if compare_mechanical:
            experiments.append(('coating_only',[i for i,r in enumerate(included) if r['severity']=='coating']))
        experiments.append(('with_synthetic',list(range(len(included)))))
        for name,indices in experiments:
            train_data=torch.cat((X['train'],synth_features[indices])) if indices else X['train']
            target=labels['train']+[1]*len(indices)
            v_f1,v_bal,strength,head=fit_state(train_data,torch.tensor(target),X['val'],labels['val'])
            probs=head(X['test']).detach().softmax(1)
            predictions=probs.argmax(1).tolist()
            counts=Counter((severity,pred) for (_,severity),pred in zip(real_expected,predictions))
            scores=metrics(labels['test'],predictions)
            entry=dict(test=scores,synthetic_count=len(indices),validation_macro_f1=v_f1,validation_balanced_accuracy=v_bal,
                       regularization=strength,
                       per_state={s:dict(total=sum(v for (label,_),v in counts.items() if label==s),
                                         correct=counts[s,int(s!='normal')])
                                  for s in ('normal','coating','mechanical')},
                       requires_review_at_060=int((probs.max(1).values<.60).sum()),
                       predictions=[dict(group=group,expected=state,prediction=('normal','damaged')[pred],
                                         damaged_score=float(prob[1]))
                                    for (group,state),pred,prob in zip(real_expected,predictions,probs)])
            report['experiments'][name]=entry
            torch.save(dict(kind=kind,encoder='mobilenet_v3_large',state_dict=head.state_dict()),
                       run/f'{kind}_{name}.pt')
            print(kind,name,scores,'examples',entry['per_state'],flush=True)
        (run/f'{kind}_test.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(run,flush=True)
    return run


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('prepare','train'))
    args=parser.parse_args()
    rows,review=load_training_rows()
    if args.command=='prepare':
        records=generate(rows,review)
        make_preview(rows,review,records)
        print(dict(Counter(r['kind'] for r in records)),EXPERIMENT)
    else:
        synthetic=json.loads((EXPERIMENT/'synthetic.json').read_text(encoding='utf8'))
        approved=set(json.loads((EXPERIMENT/'approved.json').read_text(encoding='utf8')))
        train_pair(rows,review,synthetic,approved)


if __name__=='__main__':
    main()
