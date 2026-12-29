"""Check training-only attribution, original positive preservation, and Base agreement."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.audit_erp_world import audit
from tools.erp_tiny.geometry import canonical_short

TRAIN=ROOT/'data/four_datasets_merge/releases/v2/annotations/train_base.json'
SPLIT=TRAIN.parents[1]/'manifests/split_rules.json'
OLD=ROOT/'data/metadata/erp_v2_world_train.json'


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def reliable(r):
    return r['score']>=(.18 if len(set(r['views']))>=2 else .35)


def key(r):
    return (r['image_id'],r['category_id'],r['score'],tuple(r['bbox']),tuple(sorted(r['views'])))


def examine(path,novel,original):
    data=read(path)
    info=data['info']
    train=read(TRAIN)
    if (data['images']!=train['images'] or data['categories']!=train['categories']
            or info['train_sha256']!=digest(TRAIN) or len(data['images'])!=2865):
        raise ValueError('incorrect image set or vocabulary')
    if path!=OLD and (info['role']!='training_only' or info['source_sha256']!=digest(OLD)):
        raise ValueError('incorrect teacher lineage')
    original_keys=Counter(key(r) for r in original if reliable(r))
    positives=Counter(key(r) for r in data['annotations'] if reliable(r))
    if original_keys-positives:
        raise ValueError('an existing positive was removed')
    images={i['id']:i for i in train['images']}
    names={c['id']:c['name'] for c in train['categories']}
    counts=Counter()
    small_cat=Counter()
    small_images=set()
    for r in data['annotations']:
        x,y,bw,bh=r['bbox']
        im=images[r['image_id']]
        w,h=im['width'],im['height']
        if (not np.isfinite([x,y,bw,bh,r['score']]).all() or not 0<=r['score']<=1 or min(x,y)<-.001
                or min(bw,bh)<=0 or x+bw>w+.001 or y+bh>h+.001 or r['category_id'] not in names):
            raise ValueError('invalid candidate geometry')
        if r['category_id'] not in novel or not reliable(r):
            continue
        side=canonical_short([[x,y,x+bw,y+bh]],w,h)[0]
        counts['all']+=1
        if side<32:
            counts['lt32']+=1
            if side<16:
                counts['lt16']+=1
                small_cat[names[r['category_id']]]+=1
                small_images.add(r['image_id'])
                if side<8:
                    counts['lt8']+=1
                if side<6:
                    counts['lt6']+=1
        if bw*bh<=1024:
            counts['area_small']+=1
    return dict(sha256=digest(path),images=len(images),teacher=info['teacher'],
                boxes=len(data['annotations']),original_positives=sum(original_keys.values()),
                added_positives_all_classes=sum((positives-original_keys).values()),
                novel_reliable=dict(counts),novel_lt16_classes=dict(small_cat),novel_lt16_images=len(small_images),
                base_agreement=audit(TRAIN,path,sorted(novel),.35,.18,(1333,800)))


def summarize(base,teacher):
    novel={i for group in read(SPLIT)['cohorts'].values() for i in group}
    if len(novel)!=18:
        raise ValueError('novel split')
    old=read(OLD)['annotations']
    results={'original':examine(OLD,novel,old)}
    path=base/teacher/'teacher.json'
    if path.exists():
        if read(path.parent/'done.json')['teacher_sha256']!=digest(path):
            raise ValueError('export digest')
        results['augmented']=examine(path,novel,old)
    for name,x in results.items():
        print(name,x['novel_reliable'],x['novel_lt16_images'],'images','Base under 16',x['base_agreement']['lt16'])
    (base/'teacher_audit.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('base',type=Path)
    cli.add_argument('--teacher',default='teacher')
    summarize(**vars(cli.parse_args()))
