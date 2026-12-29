"""Re-score only retained, matched slots and verify the complete unmodified control before evaluation."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from .scale_complement_replay import (DEFAULT, EMPTY, StudentGeometry, archive, by_image, check,
        digest, inputs, load_sector, predictions, read, table)
    from .scale_confidence import CASES, evaluate
except ImportError:
    from scale_complement_replay import (DEFAULT, EMPTY, StudentGeometry, archive, by_image, check,
        digest, inputs, load_sector, predictions, read, table)
    from scale_confidence import CASES, evaluate


def rescore(head,reference,more,geo):
    check(len(head)==len(reference),'slot count changed')
    source = by_image([r for r in head if r['category_id'] in geo.novel])
    dest = by_image([r for r in reference if r['category_id'] in geo.novel])
    slots = defaultdict(list)
    for j,(a,b) in enumerate(zip(head,reference)):
        if a['category_id'] in geo.novel:
            check(a['image_id']==b['image_id'] and b['category_id'] in geo.novel,'order changed')
            slots[a['image_id']].append(j)
        else:
            check(a==b,'Base mismatch')
    outputs = {k:list(reference) for k in CASES}
    totals = Counter()
    for i,positions in slots.items():
        w,h = geo.wh[geo.order[i]]
        bank,stats = evaluate(source[i],more.get(i,EMPTY),w,h,i)
        totals.update(stats)
        check(np.array_equal(bank['original'][:,:2],dest[i][:,:2]) and
              np.allclose(bank['original'][:,2:],dest[i][:,2:],atol=1.e-9,rtol=0.),'original replay changed')
        for case,det in bank.items():
            check(np.array_equal(det[:,2:],bank['original'][:,2:]),'different coordinates')
            for idx,score in zip(positions,det[:,1]):
                if score!=reference[idx]['score']:
                    outputs[case][idx] = dict(reference[idx],score=float(score))
    check(outputs['original']==reference,'incorrect control')
    return outputs,dict(totals)


def variants(recipe):
    for family in recipe['families']:
        for seed in recipe['seeds']:
            yield family+('' if seed==3407 else '_'+str(seed))


def run(root,recipe,only=None,complete=False):
    cfg = read(recipe)
    base = read(recipe.with_name(cfg['sources']))
    jobs = list(variants(cfg))
    check(cfg['cases']==list(CASES) and len(jobs)==len(set(jobs)) and (not only or set(only)<=set(jobs))
          and not (only and complete),'unexpected confidence cases')
    geo = StudentGeometry(root)
    prior,sector = load_sector(root/'sector_prior.json','sector',base['sector'])
    code = digest({k:sha256(Path(__file__).with_name(k+'.py').read_bytes()).hexdigest()
                   for k in ('scale_confidence','scale_confidence_replay','scale_complement',
                             'scale_complement_replay','fusion','bag_geometry')})
    path = root/'scale_confidence.csv'
    saved = {}
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                k = r['base'],r['case']
                check(k[0] in jobs and k[1] in CASES and k not in saved and r['code']==code,'changed study')
                saved[k] = r
    for base_key in only or jobs:
        spec = base['jobs'][base_key]
        parent = 'sc_'+base_key+'_boxes'
        original = read(root/parent/'done.json')
        ref = read(root/parent/'audit.json')
        rows,extra,proof = inputs(root,spec,prior,geo)
        check(all(original['proof'][k]==v for k,v in proof.items()) and original['proof']['sector']==sector
              and not original['extra_model'] and not original['external_teacher'],'not the same student')
        source = predictions(root,parent)
        changed,counts = rescore(rows,source,extra,geo)
        proof.update(code=code,counts=counts,sector=sector,model=base['model'],reference=ref['predictions_sha256'])
        for mode in CASES:
            idx = base_key,mode
            key = parent if mode=='original' else 'cf_'+base_key+'_'+mode
            if idx in saved:
                r = saved[idx]
                check(r['job']==key and r['input']==digest(proof)
                      and r['output']==read(root/key/'audit.json')['predictions_sha256']
                      and r['output']==sha256((root/key/'predictions.bbox.json').read_bytes()).hexdigest()
                      and changed[mode]==predictions(root,key),'invalid stored scores')
                continue
            info = ref if mode=='original' else archive(root,key,parent,mode,'同一组框对称置信度 '+mode,
                                                        changed[mode],proof)
            val = info['scores']
            check(val['Base_AP50']==ref['scores']['Base_AP50'] and info['boxes']==ref['boxes'],
                  'changed Base or slot budget')
            record = dict(base=base_key,case=mode,job=key,**counts,
                    **{k:val[k] for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP','Novel_AP50','Base_AP50')},
                    input=digest(proof),output=info['predictions_sha256'],code=code)
            saved[idx] = record
            table(path,[saved[a,b] for a in jobs for b in CASES if (a,b) in saved])
            print(key,*(round(record[k],4) for k in ('Novel_AP_s','Novel_AP50_s','Novel_AP')),flush=True)
    check(saved and (not complete or len(saved)==len(jobs)*len(CASES)),'missing confidence observations')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'scale_confidence.json')
    cli.add_argument('--only',nargs='+')
    cli.add_argument('--complete',action='store_true')
    run(**vars(cli.parse_args()))
