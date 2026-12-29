"""Run the unpacked dual inference CLI and check all output coordinates and scores."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

try:
    from .anchor_replay import EXPERT, EVAL_TEACHER, native_key, DEFAULT
    from .resolution_validate import ROOT, check, compare, read, table
except ImportError:
    from anchor_replay import EXPERT, EVAL_TEACHER, native_key, DEFAULT
    from resolution_validate import ROOT, check, compare, read, table


CASES = [('rb_context','confident'),('rb_context_3408','confident'),('rb_context_3409','confident'),
         ('rb_context','anchor'),('rb_context_3408','anchor'),('rb_context_3409','anchor'),
         ('student','confident'),('rb_tight','confident'),('student','agree')]


def run(root,image_root,recipe):
    root = root.resolve()
    kit = read(root/'pair_kit.json')
    folder = root/kit['directory']
    check(sha256((root/'pair_kit.zip').read_bytes()).hexdigest()==kit['sha256']
          and folder.resolve().parent==root,'invalid inference package')
    subprocess.run([sys.executable,'-B','-E',kit['test']],cwd=folder,check=True)
    cfg = read(recipe)
    spec = read(recipe.with_name(cfg['sources']))
    check(sha256(EXPERT.read_bytes()).hexdigest()==EVAL_TEACHER==cfg['teacher'],'different teacher history')

    def detections(name):
        p = root/name/'predictions.bbox.json'
        check(sha256(p.read_bytes()).hexdigest()==read(root/name/'audit.json')['predictions_sha256']
              ==read(root/name/'done.json')['predictions_sha256'],'incorrect input '+name)
        return p

    report = []
    for name,method in CASES:
        key = cfg['reference'][method] if name=='student' else 'td_'+name+'_'+method
        student = spec['jobs'][name]['budget']
        native = native_key(read(root/student/'done.json')['job']['source'])
        protected = read(root/spec['jobs'][name]['head']/'done.json')['job']['source']
        checkpoint = read(root/student/'done.json')['input_sha256']
        check(all(read(root/which/'done.json')['input_sha256']==checkpoint for which in (native,protected)),
              'different student checkpoints')
        args = dict(tables=folder,images=root/'panorama_images.json',image_root=image_root.resolve(),
                    native=detections(native),student=detections(student),protected=detections(protected),
                    world=EXPERT,recovery='standard' if method=='agree' else method)
        signature = sha256((kit['sha256']+key).encode())
        for k,p in sorted(args.items()):
            if isinstance(p,Path) and p.is_file():
                signature.update(k.encode())
                signature.update(sha256(p.read_bytes()).digest())
        out = root/('paircheck_'+signature.hexdigest()[:16]+'_'+key+'.json')
        args['output'] = out
        if not out.exists():
            cmd = [sys.executable,'-B','-E','tools/erp_tiny/pair_infer.py']
            for k,v in args.items():
                cmd.extend(['--'+k.replace('_','-'),str(v)])
            subprocess.run(cmd,cwd=folder,check=True)
        ref = detections(key)
        result = read(out)
        score,px = compare(result,read(ref))
        report.append(dict(job=key,seed=read(root/student/'done.json')['job']['seed'],native=native,
                    student=student,protected=protected,images=len({r['image_id'] for r in result}),
                    rows=len(result),max_score_error=score,max_pixel_error=px,
                    sha256=sha256(out.read_bytes()).hexdigest(),reference=sha256(ref.read_bytes()).hexdigest(),
                    inputs=signature.hexdigest(),kit=kit['sha256']))
        table(root/'pair_validation.csv',report)
        print(key,len(result),score,px,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--recipe',type=Path,default=DEFAULT.parent/'teacher_series.json')
    cli.add_argument('--image-root',type=Path,default=ROOT/'data/four_datasets_merge/releases/v1/images/val')
    run(**vars(cli.parse_args()))
