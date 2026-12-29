"""Simulate a per-image CLIP budget using cached, independently verified candidate scores."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

try:
    from .admission_replay import measurements
    from .audit import check, read, table
    from .clip_cache import load_rows, selected
    from .clip_replay import short_side
    from .local_result import archive
    from .nested_replay import digest
    from .patch_budget import choose, subset
    from .prepare import DEFAULT
except ImportError:
    from admission_replay import measurements
    from audit import check, read, table
    from clip_cache import load_rows, selected
    from clip_replay import short_side
    from local_result import archive
    from nested_replay import digest
    from patch_budget import choose, subset
    from prepare import DEFAULT


def run(root,recipe,complete=False,export_methods=()):
    cfg = read(recipe)
    jobs,variants = cfg['jobs'],cfg['variants']
    check(set(export_methods)<=set(variants),'unknown selective policy')
    path = root/'patch_budget.csv'
    code = digest([Path(__file__).with_name(k+'.py').read_text(encoding='utf8')
                   for k in ('patch_budget','patch_budget_replay')]+[variants])
    records = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                k = row['job'],row['method']
                check(k[0] in jobs and k[1] in variants and k not in records and row['code_sha256']==code,
                      'changed selection experiment')
                records[k] = row
    for name in jobs:
        target = 'cp_'+name+'_tangent'
        if not (root/target/'done.json').exists():
            check(not complete,'missing verification scores')
            continue
        images,novel,before,source = load_rows(root,name)
        idx = selected(before,novel)
        query = [before[j] for j in idx]
        im = np.array([r['image_id'] for r in query])
        labels = np.array([r['category_id'] for r in query])
        scores = np.array([r['score'] for r in query])
        short = short_side(images,query)
        # Freeze request masks from the detector alone, before reading any CLIP outputs.
        masks = {mode:choose(im,labels,scores,short,k,order) for mode,(k,order) in variants.items()}
        for mode,(k,order) in variants.items():
            check(masks[mode].sum()==np.minimum(np.unique(im,return_counts=True)[1],k).sum(),
                  'verification count varies across matched policies')
        _,_,after,h = load_rows(root,target)
        meta = read(root/target/'done.json')
        check(meta['reference_sha256']==source and meta['job']['profile']=='tangent' and
              meta['extra_model']=='CLIP ViT-B/32' and subset(before,after,idx,np.ones(len(idx),bool))==after,
              'incompatible verification cache')
        for mode,mask in masks.items():
            key = name,mode
            new = subset(before,after,idx,mask)
            out = digest(new)
            if key in records:
                row = records[key]
                check(row['predictions_sha256']==out and row['reference_sha256']==source and row['clip_sha256']==h,
                      'different selection outcome')
                if mode not in export_methods:
                    continue
            metrics = measurements(new,root/name)
            check(metrics['Base_AP50']==read(root/name/'audit.json')['scores']['Base_AP50'],'Base altered')
            if mode in export_methods:
                archive(root,'k_'+name+'_'+mode,name,mode,'限量 CLIP 局部复核，'+mode,new,
                        dict(code=code,cache=h,number=int(mask.sum())),
                        extra_model='CLIP ViT-B/32',external=bool(meta['external_teacher']))
            records[key] = dict(job=name,method=mode,**metrics,
                  crops=int(mask.sum()),requests_per_image=float(mask.sum()/len(images)),
                  share=float(mask.mean()),full_count=len(mask),teacher=int(meta['external_teacher']),
                  reference_sha256=source,clip_sha256=h,predictions_sha256=out,code_sha256=code)
            print(name,mode,int(mask.sum()),*(round(metrics[k],3)for k in
                       ('AP_s','common_AP_s','Novel_AP50','Novel_AP','tp614')),flush=True)
            table(path,[records[n,v] for n in jobs for v in variants if (n,v) in records])
    check(records and (not complete or len(records)==len(variants)*len(jobs)),'missing selective measurements')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'patch_budget.json')
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--export-methods',nargs='+',default=())
    run(**vars(cli.parse_args()))
