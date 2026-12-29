"""Reconcile online predictions with their offline counterparts and report timing scope."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

try:
    from .audit import V2, check, read, table
    from .pair_policy import ADAPTIVE, pick
    from .detail_policy import PASSES
    from .consensus import branches
    from .horizon import PROFILES as STRIPS, layout
    from .student_prior import PROFILES as NESTED
    from .projection import PROFILES as PROJECTIONS, choose_projection, VIEWS
except ImportError:
    from audit import V2, check, read, table
    from pair_policy import ADAPTIVE, pick
    from detail_policy import PASSES
    from consensus import branches
    from horizon import PROFILES as STRIPS, layout
    from student_prior import PROFILES as NESTED
    from projection import PROFILES as PROJECTIONS, choose_projection, VIEWS


REPLAY = dict(e_pair15='a_s15', e_cap3='d_cap3', e_ctx='c_all', e_flat2='a_flat2',
              e_tiles='h_tiles', e_odds='h_odds', e_mid2='h_single', e_align='v_pair_align',
              e_align_odds='v_pair_odds', e_vote='v_vote', e_joint='v_joint', e_guard='v_guard',
              e_joint_odds='v_joint_odds', e_multi='v_plain', e_scene='q_scene',
              e_binary='u_binary_fp32', e_overlap='u_overlap_fp32', e_visible='u_visible')


def predictions(base, name):
    raw = (base/name/'predictions.bbox.json').read_bytes()
    check(sha256(raw).hexdigest()==read(base/name/'audit.json')['predictions_sha256'], 'predictions changed')
    return json.loads(raw)


def compare(base, live, replay):
    a, b = (predictions(base, key) for key in (live, replay))
    check(len(a)==len(b), 'different detection counts')
    check(all((r['image_id'], r['category_id'])==(s['image_id'],s['category_id']) for r,s in zip(a,b)),
          'different class or order')
    box_error = max(abs(x-y) for r,s in zip(a,b) for x,y in zip(r['bbox'],s['bbox']))
    score_error = max(abs(r['score']-s['score']) for r,s in zip(a,b))
    left, right = (read(base/key/'audit.json')['scores'] for key in (live, replay))
    metric_error = max(abs(left[k]-right[k]) for k in left)
    check(box_error<.001 and score_error<1e-6 and metric_error<.001, 'offline/online mismatch')
    return box_error, score_error, metric_error


def summarize(base):
    with (base/'jobs.csv').open(encoding='utf-8-sig') as stream:
        jobs = {r['job']: r for r in csv.DictReader(stream)}
    images = {im['id']: im for im in read(V2/'annotations/val_full.json')['images']}
    rows = []
    for name, item in jobs.items():
        if item['state']!='done' or not item['test_ms'] or not (base/name/'collected.json').exists():
            continue
        folder = base/name
        run = read(folder/'done.json')
        profile = item['profile']
        phase = 'infer' if run['job']['action']=='infer' else 'val'
        count = 1
        if profile in ('flat2','belt2','pad2','visible2'):
            count = 3
        if profile in ('flat3','belt3'):
            count = 4
        stats = dict(job=name, phase=phase, profile=profile, gpu=item['gpu'], rolling_median_ms=item['test_ms'],
                     peak_mib=item['peak_mib'], forwards=len(images)*count, global_ms=None, detail_ms=None,
                     merge_ms=None, test_step_mean_ms=None, test_step_median_ms=None, test_step_p95_ms=None,
                     skip=None, large=None, double=None, triple=None, tiles=None, projected=None, adjacent=None, replay=None, max_box_error=None,
                     max_score_error=None, max_metric_error_pp=None,raw_max_metric_error_pp=None,
                     raw_metric=None,exact_after_score_cast=None,exact_after_box_cast=None)
        if (folder/'timing.json').is_file():
            rec = read(folder/'timing.json')
            time = np.asarray(rec['samples'], dtype=float)
            check(time.shape==(len(images),4) and set(time[:,0])==set(images), 'timing records')
            check(np.isfinite(time).all() and np.all(time[:,1:]>=0), 'invalid times')
            ms = time[20:,1:]*1000
            per_image = ms.sum(1)
            check(np.allclose(ms.mean(0),run['pair_mean_ms']), 'timing checksum')
            stats.update(global_ms=ms[:,0].mean(), detail_ms=ms[:,1].mean(), merge_ms=ms[:,2].mean(),
                         test_step_mean_ms=per_image.mean(), test_step_median_ms=np.median(per_image),
                         test_step_p95_ms=np.percentile(per_image,95))
            choices = rec['choices']
            if profile in NESTED:
                p = NESTED[profile]
                expected = {str(i): [s.geometry for s in p.specs(im['width'],im['height'])]
                            for i,im in images.items()}
                count = sum(len(v) for v in expected.values())
                check(choices==expected and run.get('windows')==count,'unexpected nested views')
                check(np.all(time[:,2]>0),'missing nested detail')
                tiles = sum(expected[str(i)][-1][1] < im['height'] for i,im in images.items())
                stats.update(forwards=len(images)+count,double=count-len(images),
                             triple=len(images)-tiles,tiles=tiles)
            elif profile in STRIPS:
                expected = {str(i):layout(im['width'],im['height'],profile).geometry for i,im in images.items()}
                check(choices==expected and run.get('windows')==len(images), 'unexpected strip crop or size')
                check(np.all(time[:,2]>0), 'missing detail pass')
                tiles = sum(expected[str(i)][1] < im['height'] for i,im in images.items())
                stats.update(forwards=2*len(images),tiles=tiles,triple=len(images)-tiles)
            elif profile=='combo_scene':
                check(set(choices)==set(map(str,images)),'missing scene decisions')
                for i,im in images.items():
                    fixed=pick(im['width'],im['height'],'triple')
                    valid=(fixed,) if fixed in ('native','triple') else (fixed,'adjacent')
                    check(choices[str(i)] in valid,'invalid scene routing')
                if name=='e_scene' and (base/'q_scene/choices.json').is_file():
                    check(choices==read(base/'q_scene/choices.json'),'replayed scene routing')
                check(all((d==0)==(choices[str(int(i))]=='native') for i,_,d,_ in time),'skipped detail')
                check(run['scene_sha256']==sha256((base/'scene.json').read_bytes()).hexdigest(),'scene table')
                picks=Counter(choices.values())
                stats.update(forwards=2*len(images)-picks['native']+picks['adjacent'],skip=picks['native'],
                             large=picks['large'],double=picks['double'],triple=picks['triple'],
                             adjacent=picks['adjacent'])
            elif profile in PROJECTIONS:
                expected = {str(i):choose_projection(im['width'],im['height']) for i,im in images.items()}
                check(choices==expected,'wrong projection profile')
                check(all((d==0)==(choices[str(int(i))]=='native') for i,_,d,_ in time),'skipped projection')
                picks=Counter(choices.values())
                check(run.get('windows',0)==VIEWS*picks['projected'],'unexpected number of views')
                stats.update(forwards=2*len(images)-picks['native']+(VIEWS-1)*picks['projected'],
                             skip=picks['native'],projected=picks['projected'],double=picks['double'],
                             large=picks['large'],triple=picks['triple'])
            elif profile.startswith('combo_multi_'):
                expected = {str(i):list(branches(im['width'],im['height'])) for i,im in images.items()}
                check(choices==expected,'adjacent resolution routing')
                check(all((d==0)==(not choices[str(int(i))]) for i,_,d,_ in time),'skipped adjacent pass')
                picks=Counter(k for names in choices.values() for k in names)
                stats.update(forwards=len(images)+sum(picks.values()),skip=sum(not x for x in choices.values()),
                             double=picks['double'],triple=picks['triple'],large=picks['large'],tiles=0)
            elif profile in ADAPTIVE or profile in ('combo_align','combo_align_odds'):
                mode=ADAPTIVE.get(profile,'triple')
                expected = {str(i):pick(im['width'],im['height'],mode) for i,im in images.items()}
                check(choices==expected,'resolution routing')
                check(all((d==0)==(choices[str(int(i))]=='native') for i,_,d,_ in time),'wrong skipped pass')
                picks = Counter(choices.values())
                check(run.get('windows',0)==PASSES['flat2']*picks['flat2'],'unexpected tiled passes')
                stats.update(forwards=len(images)+sum(PASSES[k]*v for k,v in picks.items()),
                             skip=picks['native'], tiles=picks['flat2'], large=picks['large'],
                             double=picks['double'], triple=picks['triple'])
            elif profile in ('combo_f2','combo_b2','combo_pad2','combo_vis2','combo_b3','combo_f3','combo_b3u'):
                stats['forwards'] = len(images)+run['windows']
            elif profile.startswith('route_'):
                stats['forwards'] = len(images)+sum(map(len,choices.values()))
            else:
                stats['forwards'] = 2*len(images)
            replay=REPLAY.get(name)
            model={'last':'orig','f_dense':'dense','f_dense_focus':'focus'}.get(run['job']['source'])
            if profile=='combo30' and model:
                replay={'orig':'a_s30','dense':'pair_h30','focus':'pair_g30'}[model]
            if profile.startswith(('combo_multi_box_','combo30_box_')):
                check(run['box_sha256']==sha256((base/'box_models.json').read_bytes()).hexdigest(),
                      'different frozen Base box table')
                mode=profile.rsplit('_',1)[-1]
                if mode=='joint':
                    check(run['calibration_sha256']==sha256((base/'quality.json').read_bytes()).hexdigest(),
                          'different quality weights')
                if model:
                    if profile.startswith('combo30_'):
                        replay='bx_'+model+'_fixed_'+mode
                    elif mode=='joint':
                        replay='bx_'+model+'_joint'
                    else:
                        replay='box_'+model+'_'+mode
                        if mode=='flat':
                            replay+='_fp32'
            if profile.startswith('combo_multi_quality_'):
                check(run['calibration_sha256']==sha256((base/'quality.json').read_bytes()).hexdigest(),
                      'different frozen Base quality table')
                if model:
                    replay='k_'+model+'_'+profile.split('combo_multi_quality_',1)[1]
            if replay:
                stats['replay'] = replay
                if not (base/replay/'audit.json').is_file():
                    stats['replay'] = 'pending_' + replay
                    print(name, 'missing independent replay', replay)
                    rows.append(stats)
                    continue
                if replay.endswith('_fp32'):
                    key=replay[:-5]
                    cast_box=key.startswith('box_')
                    if cast_box:
                        try:
                            from .box_export import corners as quantize
                        except ImportError:
                            from box_export import corners as quantize
                    else:
                        try:
                            from .score_export import quantize
                        except ImportError:
                            from score_export import quantize
                    original=predictions(base,key)
                    check(quantize(original)==predictions(base,replay)==predictions(base,name),
                          'not identical after serializing the original output as float32')
                    left,right=(read(base/k/'audit.json')['scores'] for k in (key,name))
                    delta={k:abs(left[k]-right[k]) for k in left}
                    stats['raw_metric']=max(delta,key=delta.get)
                    stats['raw_max_metric_error_pp']=max(delta.values())
                    stats['exact_after_box_cast' if cast_box else 'exact_after_score_cast']=True
                diff = compare(base, name, replay)
                stats['max_box_error'],stats['max_score_error'],stats['max_metric_error_pp'] = diff
                print(name, stats['forwards'], round(per_image.mean(),2), 'ms', 'max diffs', diff)
        rows.append(stats)
    table(base/'runtime.csv',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    summarize(parser.parse_args().base)
