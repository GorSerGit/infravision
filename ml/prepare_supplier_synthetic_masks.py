import argparse
from collections import Counter
import json
import math
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from supplier_recommendation import DATA, crop_file, load_training_rows, read_image
import train_supplier_synthetic_coating as coating

EXPERIMENT = DATA / 'synthetic_defects_masks_v2'
CLASSES = {'coating': 0, 'mechanical': 1}


def recipient_image(row, preview, region, reviews):
    item = coating.approved_crop(row, reviews)
    crop = read_image(crop_file(item))
    surface = coating.scale_box(region, preview, crop.size)
    if row['kind'] == 'tksh' or row.get('state_input') == 'crop':
        image = crop
    else:
        image = read_image(row['source'])
        x0, y0, x1, y1 = item['box']
        if crop.size != (x1-x0, y1-y0):
            raise ValueError(f'Unaligned recipient: {row["id"]}')
        surface = (x0+surface[0],y0+surface[1],x0+surface[2],y0+surface[3])
    if row['kind'] == 'rq':
        side = round(min(image.size)*224/232)
        x0,y0 = (image.width-side)//2,(image.height-side)//2
        surface = (max(surface[0],x0),max(surface[1],y0),
                   min(surface[2],x0+side),min(surface[3],y0+side))
    if min(surface[2]-surface[0],surface[3]-surface[1])<10:
        raise ValueError(f'Recipient region is too small: {row["id"]}')
    return image, surface


def streak(image, surface, donor, rng):
    left,top,right,bottom=surface
    width=max(5,round((right-left)*rng.uniform(.30,.45)))
    height=max(8,round((bottom-top)*rng.uniform(.65,.90)))
    x,y=rng.randrange(left,right-width+1),rng.randrange(top,bottom-height+1)
    box=x,y,x+width,y+height
    base=np.asarray(image.crop(box),dtype=np.float32)
    texture=np.asarray(donor.resize((width,height),Image.Resampling.LANCZOS),dtype=np.float32)
    yy,xx=np.mgrid[0:1:complex(0,height),0:1:complex(0,width)]
    alpha=np.zeros_like(yy)
    for pos in (.25,.48,.70):
        drift=rng.uniform(-.12,.12)
        spread=rng.uniform(.035,.08)
        length=rng.uniform(.45,.99)
        flow=np.exp(-((xx-pos-drift*yy)/spread)**2)*np.clip(1-yy/length,0,1)
        alpha=np.maximum(alpha,flow*rng.uniform(.32,.72))
    noise=np.asarray(Image.fromarray(
        np.random.default_rng(rng.randrange(2**32)).integers(80,256,(11,5),dtype=np.uint8)
    ).resize((width,height),Image.Resampling.BICUBIC),dtype=np.float32)/255
    rust=np.clip((texture[...,0]-texture[...,2]-6)/36,0,1)
    alpha=(alpha*noise*rust*np.clip(yy*14,0,1))[...,None]
    tone=np.clip(base.mean()/145,.62,1.23)
    pixels=np.clip(base*(1-alpha)+texture*tone*alpha,0,255).astype(np.uint8)
    result=image.copy()
    result.paste(Image.fromarray(pixels),(x,y))
    return result,box


def dent(image, surface, rng):
    x0,y0,x1,y1=surface
    w=max(8,round((x1-x0)*.85))
    h=max(8,round((y1-y0)*.60))
    x,y=rng.randrange(x0,x1-w+1),rng.randrange(y0,y1-h+1)
    box=x,y,x+w,y+h
    original=np.asarray(image.crop(box)).astype(np.float32)
    gy,gx=np.mgrid[0:h,0:w].astype(np.float32)
    yy=gy/max(1,h-1)*2-1
    xx=gx/max(1,w-1)*2-1
    ridge=xx-.27*yy
    taper=np.clip(1-xx**2-yy**2,0,1)**2
    radius=np.exp(-((ridge/.36)**2+(yy/.68)**2))
    warped=cv2.remap(original,gx-rng.uniform(.03,.07)*w*radius*taper,
                     gy+(.05*h)*radius*taper,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    # A concave crease has a bright lip and shadow on opposite sides.
    lighting=(np.exp(-((ridge+.13)/.10)**2)-np.exp(-((ridge-.08)/.16)**2))
    lighting *= taper*np.exp(-(yy/.66)**2)*rng.uniform(24,42)
    output=np.clip(warped+lighting[...,None],0,255).round().astype(np.uint8)
    result=image.copy()
    result.paste(Image.fromarray(output),(x,y))
    return result,box


def export_sample(row, donor, name, image, result, region, defect, method):
    sample_id=f'{row["kind"]}_{row["group"]}_{name}'
    x0,y0,x1,y1=region
    before=np.asarray(image.crop(region),dtype=np.int16)
    after=np.asarray(result.crop(region),dtype=np.int16)
    changed=np.max(np.abs(after-before),axis=2)>0
    if changed.sum()<20:
        print('Skipped invisible modification',sample_id,flush=True)
        return None
    mask=Image.new('L',image.size,0)
    mask.paste(Image.fromarray(changed.astype(np.uint8)*255),(x0,y0))
    bbox=mask.getbbox()
    width,height=image.size
    a,b,c,d=bbox
    normalized=((a+c)/(2*width),(b+d)/(2*height),(c-a)/width,(d-b)/height)
    classes=CLASSES[defect]
    paths={'file':f'images/{sample_id}.png','mask':f'masks/{sample_id}.png',
           'yolo_detection':f'labels/{sample_id}.txt','yolo_segmentation':f'labels_seg/{sample_id}.txt'}
    for key in paths:
        (EXPERIMENT/paths[key]).parent.mkdir(parents=True,exist_ok=True)
    result.save(EXPERIMENT/paths['file'])
    mask.save(EXPERIMENT/paths['mask'])
    (EXPERIMENT/paths['yolo_detection']).write_text(
        str(classes)+' '+' '.join(f'{point:.7f}' for point in normalized)+'\n',encoding='ascii')
    # PNG is authoritative. The polygon form approximates connected regions without holes.
    contours,_=cv2.findContours(changed.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    polygons=[]
    for contour in contours:
        coordinates=cv2.approxPolyDP(contour,.8,True).reshape(-1,2)
        if len(coordinates)<3 or cv2.contourArea(contour)<2:
            continue
        points=' '.join(f'{(x0+x)/width:.7f} {(y0+y)/height:.7f}' for x,y in coordinates)
        polygons.append(f'{classes} {points}')
    if not polygons:
        raise ValueError(f'No usable YOLO segmentation polygon for {sample_id}')
    (EXPERIMENT/paths['yolo_segmentation']).write_text('\n'.join(polygons)+'\n',encoding='ascii')
    return dict(**paths,id=sample_id,kind=row['kind'],group=row['group'],source_id=row['id'],
                donor_group=donor['group'] if donor else None,method=method,origin='synthetic',
                severity=defect,split='train',defect_box=bbox,mask_pixels=int(changed.sum()),
                size=image.size,polygon_count=len(polygons))


def montage(rows):
    for kind in ('tksh','rq'):
        subset=[r for r in rows if r['kind']==kind]
        w,h=220,170
        canvas=Image.new('RGB',(w*5,h*math.ceil(len(subset)/5)),'white')
        draw=ImageDraw.Draw(canvas)
        for i,row in enumerate(subset):
            im=read_image(EXPERIMENT/row['file'])
            a,b,c,d=row['defect_box']
            dx,dy=max(6,c-a),max(6,d-b)
            crop=im.crop((max(0,a-2*dx),max(0,b-2*dy),min(im.width,c+2*dx),min(im.height,d+2*dy)))
            thumb=ImageOps.contain(crop,(w-5,h-29))
            x,y=w*(i%5),h*(i//5)
            canvas.paste(thumb,(x+(w-thumb.width)//2,y))
            draw.text((x+3,y+h-27),row['id'],fill='black')
            draw.text((x+3,y+h-13),row['method'],fill='black')
        canvas.save(EXPERIMENT/f'{kind}_review.jpg',quality=93)


def prepare():
    rows,reviews=load_training_rows()
    lookup={r['id']:r for r in rows}
    rng=random.Random(207)
    new_rng=random.Random(1297)
    old_project=coating.EXPERIMENT
    previous=json.loads((old_project/'approved.json').read_text(encoding='utf8'))
    previous=set(previous)
    records=[]
    for ident,(preview,region) in coating.RECIPIENTS.items():
        row=lookup[ident]
        if row['split']!='train' or row['severity']!='normal':
            raise ValueError(f'Invalid synthetic recipient: {ident}')
        image,surface=recipient_image(row,preview,region,reviews)
        for index,(donor_id,(donor_preview,donor_rect)) in enumerate(coating.DONORS[row['kind']].items()):
            donor=lookup[donor_id]
            if donor['split']!='train' or donor['severity']!='coating':
                raise ValueError(f'Invalid donor: {donor_id}')
            original=read_image(crop_file(coating.approved_crop(donor,reviews)))
            texture=original.crop(coating.scale_box(donor_rect,donor_preview,original.size))
            result,area=coating.blend_corrosion(image,surface,texture,rng)
            if f'{row["kind"]}_{row["group"]}_{index}.jpg' in previous:
                records.append(export_sample(row,donor,f'spot{index}',image,result,area,'coating','rust_spot'))
            if index==1:
                result,area=streak(image,surface,texture,new_rng)
                records.append(export_sample(row,donor,'streak',image,result,area,'coating','rust_streak'))
        result,area=dent(image,surface,new_rng)
        records.append(export_sample(row,None,'dent',image,result,area,'mechanical','panel_dent'))
    records=[r for r in records if r]
    (EXPERIMENT/'synthetic.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    (EXPERIMENT/'classes.json').write_text(json.dumps(CLASSES,indent=2),encoding='utf8')
    montage(records)
    print(dict(Counter((r['kind'],r['method']) for r in records)),flush=True)
    print(EXPERIMENT,flush=True)


if __name__=='__main__':
    prepare()
