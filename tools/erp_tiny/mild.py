"""Cross two train-time teacher choices with two test-time mappings at three fixed seeds."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import numpy as np

try:
    from .audit import annotation, check, read, save, table
    from .paired import resample
    from .series import ORIGINAL, effect, measure
    from .support import classes
except ImportError:
    from audit import annotation, check, read, save, table
    from paired import resample
    from series import ORIGINAL, effect, measure
    from support import classes


TESTS = {
    'density_on_native': {'dense':1,'control':-1},
    'density_on_mild': {'dense_mild':1,'control_mild':-1},
    'warp_on_control': {'control_mild':1,'control':-1},
    'warp_on_dense': {'dense_mild':1,'dense':-1},
    'joint_vs_control': {'dense_mild':1,'control':-1},
    'interaction': {'dense_mild':1,'dense':-1,'control_mild':-1,'control':1},
}


def pairs(root, plan):
    for seed in (3407,3408,3409):
        suffix = '' if seed==3407 else '_'+str(seed)
        for arm in ('control','dense'):
            key = 't_'+arm+suffix
            projected = 'l_mild_'+arm+suffix
            if not (root/key/'audit.json').is_file() or not (root/projected/'audit.json').is_file():
                continue
            a,b = (read(root/name/'done.json') for name in (key,projected))
            check(a['job']==plan[key] and b['job']==plan[projected],'unexpected pairing')
            check(a['job']['config']==arm and a['job']['action']=='train' and a['job']['steps']==4000
                  and a['job']['seed']==b['job']['seed']==seed,'wrong seed or schedule')
            check(a['job']['profile']=='native' and b['job']['profile']=='lat_mild'
                  and b['job']['action']=='infer' and b['job']['source']==key,'wrong inference profile')
            check(a['input_sha256']==ORIGINAL and b['input_sha256']==a['checkpoint_sha256'],
                  'inference must reuse exactly the paired checkpoint')
            yield seed,arm,key,projected


def summarize(root, complete=False):
    gt = annotation('novel')
    tests, counts = resample(gt, 2000, 'scene')
    _, meta, _ = classes(gt)
    common = np.array([bool(r['supported']) for r in meta.values() if r['small_gt']])
    records, rows = defaultdict(dict), []
    plan = {j['id']:j for j in read(root/'plan.json')['queue']}
    for seed,arm,a,b in pairs(root,plan):
        for name,group in ((a,arm),(b,arm+'_mild')):
            values, draws = measure(root,name,gt,counts,common)
            records[group][seed] = (values,draws)
            rows.append(dict(seed=seed,job=name,group=group,**values))
    check(rows and (not complete or len(rows)==12),'incomplete latitude experiment')
    results = {}
    for name,coefficients in TESTS.items():
        out = effect(records,coefficients,len(tests))
        if out:
            results[name] = out
            print(name,out['matched_seeds'],*[round(out['effect'][k]['mean'],3) for k in
                  ('Novel_AP_s','Novel_AP50_s','Novel_AP50','Base_AP50','lt16_match50')])
    table(root/'mild.csv',rows)
    save(root/'mild_effects.json',dict(draws=2000,scope='within_source_scene',effects=results))


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--complete',action='store_true')
    summarize(**vars(parser.parse_args()))
