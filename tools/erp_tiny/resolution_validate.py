"""Replay the extracted CLI on unannotated panoramas and compare every slot with audited exports."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

try:
    from .audit import check, read, table
    from .prepare import ROOT
except ImportError:
    from audit import check, read, table
    from prepare import ROOT


CASES = {'sc_rb_tight_boxes':('rb_tight','rb_tight',None,'bands'),
         'tr_clip_agree':('student',None,'ag_clip_dual_bands','bands'),
         'tr_four_agree':('student','student','ag_clip_dual_bands','bands'),
         'tr_joint_agree':('student',None,'ag_clip_dual','joint'),
         'tr_dual_agree':('student',None,'ag_dual_bands','bands'),
         'tr_other_agree':('student','student','ag_dual_bands','bands'),
         'sc_rb_context_boxes':('rb_context','rb_context',None,'bands')}


for method in ('anchor','soft','confident','opposite'):
    CASES['tc_clip_'+method] = CASES['tr_clip_agree']
CASES['tc_dual_confident'] = CASES['tr_dual_agree']
CASES['tc_dual_anchor'] = CASES['tr_dual_agree']
CASES['sg_rb_tight_protected'] = CASES['sc_rb_tight_boxes']
CASES['cf_rb_tight_mutual'] = CASES['sc_rb_tight_boxes']


def compare(out,ref):
    check(len(out)==len(ref)>0 and all((a['image_id'],a['category_id'])==(b['image_id'],b['category_id'])
          for a,b in zip(out,ref)),'different image or category order')
    def values(rows):
        return np.asarray([[r['score'],*r['bbox']] for r in rows],float)
    diff = np.abs(values(out)-values(ref))
    score,px = float(diff[:,0].max()),float(diff[:,1:].max())
    check(score<1.e-10 and px<1.e-7,f'inconsistent score {score} or coordinates {px}')
    return score,px


def run(root,image_root,only):
    root = root.resolve()
    kit = read(root/'resolution_kit.json')
    folder = root/kit['directory']
    check(sha256((root/'resolution_kit.zip').read_bytes()).hexdigest()==kit['sha256']
          and folder.resolve().parent==root,'kit changed')
    subprocess.run([sys.executable,'-B','-E',kit['test']],cwd=folder,check=True)
    def detections(name):
        p = root/name/'predictions.bbox.json'
        check(sha256(p.read_bytes()).hexdigest()==read(root/name/'audit.json')['predictions_sha256'],
              'incorrect archive '+name)
        return p
    report = []
    for key in only or CASES:
        source,detail,mixed,gate = CASES[key]
        base = read(root/('ag_'+source+'_bands')/'done.json')['job']['source']
        args = dict(tables=folder,images=root/'panorama_images.json',image_root=image_root.resolve(),
                    protected=detections(base),gate=gate)
        if detail is not None:
            args['extra'] = root/('extra_'+detail+'.json')
        if mixed:
            done = read(root/mixed/'done.json')
            args['mixed'] = detections(done['job']['source'])
            for role,s in done['proof']['inputs'].items():
                args[role] = detections(s)
        if key.startswith('tc_'):
            args['recovery'] = key.split('_')[-1]
        if key.startswith(('sg_','cf_')):
            args['scale'] = key.split('_')[-1]
        options = {k:v for k,v in args.items() if isinstance(v,str)}
        signature = sha256((kit['sha256']+json.dumps(options,sort_keys=True)).encode())
        for name,p in sorted(args.items()):
            if isinstance(p,Path) and p.is_file():
                signature.update(name.encode())
                signature.update(sha256(p.read_bytes()).digest())
        out = root/('check_'+signature.hexdigest()[:16]+'_'+key+'.json')
        args['output'] = out
        if not out.exists():
            cmd = [sys.executable,'-B','-E','tools/erp_tiny/resolution_infer.py']
            for k,v in args.items():
                cmd.extend(['--'+k.replace('_','-'),str(v)])
            subprocess.run(cmd,cwd=folder,check=True)
        ref = detections(key)
        result = read(out)
        score,px = compare(result,read(ref))
        record = dict(job=key,images=len({r['image_id'] for r in result}),rows=len(result),
                      max_score_error=score,max_pixel_error=px,sha256=sha256(out.read_bytes()).hexdigest(),
                      reference=sha256(ref.read_bytes()).hexdigest(),inputs=signature.hexdigest(),kit=kit['sha256'])
        print(key,len(result),score,px,flush=True)
        report.append(record)
        if not only:
            table(root/'resolution_validation.csv',report)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--image-root',type=Path,default=ROOT/'data/four_datasets_merge/releases/v1/images/val')
    cli.add_argument('--only',nargs='+',choices=list(CASES))
    run(**vars(cli.parse_args()))
