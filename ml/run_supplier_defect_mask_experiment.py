import json
from collections import Counter
from PIL import Image
from prepare_supplier_synthetic_masks import EXPERIMENT
from supplier_recommendation import load_training_rows
from train_supplier_synthetic_coating import train_pair

records=json.loads((EXPERIMENT/'synthetic.json').read_text(encoding='utf8'))
streaks={'tksh_12021864_streak','rq_lintulovo_light_panel_2024_streak','rq_commons_200922662_streak'}
dents={'tksh_12021864_dent','tksh_10000639_dent','tksh_20180523_dent','tksh_97363015_dent',
       'rq_20180911_dent','rq_20193193_dent','rq_lintulovo_light_panel_2024_dent','rq_commons_200922662_dent'}
selected=[r for r in records if r['method']=='rust_spot' or r['id'] in streaks|dents]
rows,reviews=load_training_rows()
heldout={r['group'] for r in rows if r['split']!='train'}
for r in selected:
 assert r['group'] not in heldout and r['donor_group'] not in heldout and r['split']=='train'
 with Image.open(EXPERIMENT/r['file']) as image, Image.open(EXPERIMENT/r['mask']) as mask:
  assert image.size==mask.size==tuple(r['size'])
  assert mask.getbbox()==tuple(r['defect_box'])
  assert mask.histogram()[255]==r['mask_pixels']
 for key in ('yolo_detection','yolo_segmentation'):
  assert (EXPERIMENT/r[key]).stat().st_size>0
assert len(selected)==29
(EXPERIMENT/'approved.json').write_text(json.dumps(selected,indent=2),encoding='utf8')
(EXPERIMENT/'train.txt').write_text(''.join((EXPERIMENT/r['file']).as_posix()+'\n' for r in selected),encoding='utf8')
print('Approved',dict(Counter((r['kind'],r['method']) for r in selected)),flush=True)
run=train_pair(rows,reviews,selected,{r['file'] for r in selected},dataset=EXPERIMENT,
               compare_mechanical=True,run_prefix='supplier_defect_masks_ab_')
(EXPERIMENT/'last_run.txt').write_text(str(run),encoding='utf8')
