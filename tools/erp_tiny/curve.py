"""Align nine fixed validation events with the original world_full schedule."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

try:
    from .audit import PREVIOUS, check, one, read, save, table
    from .resume90 import history, segments, verify_origin
except ImportError:
    from audit import PREVIOUS, check, one, read, save, table
    from resume90 import history, segments, verify_origin


STEPS = list(range(10000,90001,10000))


def scalar_rows(root, offset=0):
    path, = root.glob('*/vis_data/scalars.json')
    rows = {}
    for raw in path.read_bytes().splitlines():
        row = json.loads(raw)
        metrics = {k:float(v) for k,v in row.items() if '/bbox_mAP' in k}
        if not metrics:
            continue
        check(len(metrics)==12 and row['step'] not in rows,'missing or duplicated metrics')
        rows[int(row['step'])] = metrics
    check(list(rows)==[s for s in STEPS if s>offset],'unexpected validation schedule')
    return rows


def summarize(job, step, scores, audit):
    result = dict(job=job, step=step)
    for split in ('Novel','Base'):
        for key in ('','_50','_75','_s','_m','_l'):
            result[split+'_log_AP'+key] = round(scores[split+'/bbox_mAP'+key]*100,2)
    for key in ('Novel_AP','Novel_AP50','Novel_AP_s','Novel_AP50_s','Base_AP50'):
        result[key] = audit['scores'][key] if audit else None
    for section in ('u8','lt16','lt32'):
        result[section] = audit['slices'][section]['match50'] if audit else None
    result['prediction_sha256'] = audit['predictions_sha256'] if audit else None
    return result


def run(base):
    historical = scalar_rows(PREVIOUS/'runs/world_full/seed_3407')
    ref = read(base/'n90/audit.json')
    rows = [summarize('world_full',t,v,ref if t==90000 else None) for t,v in historical.items()]
    out = {}
    for job in read(base/'plan.json')['queue']:
        if not job['config'].startswith('fresh_'):
            continue
        name=job['id']
        folder=base/name
        if not (folder/'audit.json').is_file():
            continue
        meta=read(folder/'done.json')
        check(meta['job']==job and [p['step'] for p in meta['curve']]==STEPS,'wrong trajectory')
        series,offset=segments(job)
        logged=scalar_rows(folder, offset)
        if offset:
            prior,_=verify_origin(base,job)
            previous=history(prior,offset)
            check(previous==meta['curve'][:len(previous)],'resumed prefix changed')
            logged.update({v['step']:v['scores'] for v in previous})
        out[name]={}
        for item in meta['curve']:
            step=item['step']
            check(item['scores']==logged[step],'recorded metrics != scalar log')
            if step==90000:
                audit=read(folder/'audit.json')
            else:
                owner=series if step<=offset else name
                dest=base/'curves'/owner/str(step)
                dest.mkdir(parents=True,exist_ok=True)
                path=base/owner/'curve'/f'iter_{step}.bbox.json.gz'
                check(sha256(gzip.decompress(path.read_bytes())).hexdigest()==item['predictions_sha256'],
                      'intermediate predictions changed')
                if not (dest/'audit.json').exists():
                    one(base,dest,path,dict(job=job,predictions_sha256=item['predictions_sha256']),logged[step])
                audit=read(dest/'audit.json')
            check(audit['predictions_sha256']==item['predictions_sha256'],'mismatched prediction sets')
            row=summarize(series,step,logged[step],audit)
            if offset:
                row['actual_job']=series if step<=offset else name
            rows.append(row)
            out[name][str(step)]=audit
    if any('actual_job' in r for r in rows):
        for row in rows:
            row.setdefault('actual_job',row['job'])
    table(base/'curve.csv',rows)
    save(base/'curve.json',out)
    print(len(rows),'validation events. Unavailable exact historical metrics left blank.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    run(parser.parse_args().base)
