"""Fixed-count alternate-label controls, with no extra validation model."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from .admission_replay import (DEFAULT, PROFILES, V2, by_image, check, digest,
                                   input_record, measurements, native_key, read,
                                   specs, split_views, table, windows)
    from .completion import MODES, load_model, opportunities, replace
except ImportError:
    from admission_replay import (DEFAULT, PROFILES, V2, by_image, check, digest,
                                  input_record, measurements, native_key, read,
                                  specs, split_views, table, windows)
    from completion import MODES, load_model, opportunities, replace


def collect(root,name,plan,novel):
    info,rows = input_record(root,name,plan)
    native = native_key(plan[name]['source'])
    coarse,wide = input_record(root,native,plan)
    check(coarse['input_sha256']==info['input_sha256'] and plan[native]['profile']=='native' and
          all(plan[name][k]==plan[native][k] for k in ('source','seed','config')),'different native source')
    manifest = read(V2/'annotations/val_full.json')
    images = [{k:r[k] for k in ('id','width','height')} for r in manifest['images']]
    policy = PROFILES[plan[name]['profile']]
    geometry = specs(images,policy)
    shapes = {str(k):[v.geometry for v in views] for k,views in geometry.items()}
    records = windows(root/name,info,shapes)
    details = split_views(records,geometry,[c['id'] for c in manifest['categories']])
    view = by_image(wide)
    head = by_image(rows)
    index = defaultdict(list)
    for i,r in enumerate(rows):
        index[r['image_id']].append(i)
    bank = []
    empty = np.empty((0,6))
    for im in images:
        key,w,h = im['id'],im['width'],im['height']
        extra = details if policy.has_middle(w,h) else details[-1:]
        pool = np.concatenate([a.get(key,empty) for a in (view,*extra)])
        det = head.get(key,empty)
        check(len(det)==len(index[key]),'invalid original boxes')
        obs = opportunities(det,pool,novel,w,h)
        bank.append((index[key],det,obs))
    return rows,bank,info


def predict(rows,bank,model,novel,mode):
    out = list(rows)
    swaps = []
    for ids,det,obs in bank:
        _,action = replace(det,obs,model,novel,mode)
        if action is None:
            continue
        i,j = ids[action['dropped']],ids[action['donor']]
        label = action['label']
        score = .01+.99*action['probability']
        check(rows[i]['category_id'] in novel and label in novel and label!=rows[j]['category_id'],
              'overwritten Base or repeated donor class')
        out[i] = dict(rows[i],category_id=label,bbox=rows[j]['bbox'],score=score)
        swaps.append((i,score))
    check(len(out)==len(rows),'different output count')
    return out,swaps


def run(root,recipe):
    config = read(recipe)
    novel,model = load_model(root/'completion.json',config['model'])
    plan = {r['id']:r for r in read(root/'plan.json')['queue']}
    check(config['methods']==list(MODES),'incomplete controls')
    results = []
    for name in config['jobs']:
        rows,bank,info = collect(root,name,plan,novel)
        controls = {}
        for method in MODES:
            out,swaps = predict(rows,bank,model,novel,method)
            controls[method] = swaps
            if method=='shuffle':
                check(controls['joint']==swaps,'different admission scores')
            if method=='forced_shuffle':
                check(controls['forced']==swaps,'different forced slots')
            baseline = read(root/name/'audit.json')
            metrics = measurements(out,root/name)
            check(metrics['Base_AP50']==baseline['scores']['Base_AP50'] and
                  baseline['predictions_sha256']==info['predictions_sha256'],'different Base output')
            if method=='original':
                check(not swaps and out==rows and metrics['gained']==metrics['lost']==0,'control mismatch')
            results.append(dict(job=name,method=method,swaps=len(swaps),**metrics,model_sha256=config['model'],
                                student_sha256=info['predictions_sha256'],windows_sha256=info['windows_sha256'],
                                predictions_sha256=digest(out)))
            print(name,method,len(swaps),metrics['gained'],metrics['lost'],round(metrics['AP_s'],5),
                  round(metrics['Novel_AP50'],5),flush=True)
    table(root/'completion_results.csv',results)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'completion.json')
    run(**vars(cli.parse_args()))
