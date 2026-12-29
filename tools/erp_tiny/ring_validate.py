"""Compare stand-alone texture gating to the faster cached replay on the full validation panel."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import sys
import subprocess

try:
    from .pair_validate import ROOT, check, compare, read, table, EXPERT, EVAL_TEACHER, DEFAULT, native_key
    from .ring_pair import MODEL
except ImportError:
    from pair_validate import ROOT, check, compare, read, table, EXPERT, EVAL_TEACHER, DEFAULT, native_key
    from ring_pair import MODEL


def run(root):
    root = root.resolve()
    kit = read(root/'pair_kit.json')
    folder = root/kit['directory']
    model = root/'ring_gate.json'
    check(folder.resolve().parent==root and sha256((root/'pair_kit.zip').read_bytes()).hexdigest()==kit['sha256']
          and sha256(model.read_bytes()).hexdigest()==MODEL and sha256(EXPERT.read_bytes()).hexdigest()==EVAL_TEACHER,
          'wrong calibration inputs')
    spec = read(DEFAULT.parent/'scale_complement.json')['jobs']
    cli = Path(__file__).with_name('ring_pair.py').resolve()
    report = []
    for method in ('combined','bands'):
        for seed in (3407,3408,3409):
            arm = 'rb_context'+('' if seed==3407 else '_'+str(seed))
            name = 'rg_'+arm+'_'+method
            budget = spec[arm]['budget']
            native = native_key(read(root/budget/'done.json')['job']['source'])
            protected = read(root/spec[arm]['head']/'done.json')['job']['source']
            cmd = [sys.executable,'-B','-E',str(cli),'--tables',str(folder),'--gate-model',str(model),
                   '--method',method,'--images',str(root/'panorama_images.json'),
                   '--image-root',str(ROOT/'data/four_datasets_merge/releases/v1/images/val'),'--world',str(EXPERT)]
            signature = sha256((kit['sha256']+EVAL_TEACHER+MODEL+name).encode()+cli.read_bytes())
            for k in ('pair_infer','resolution_infer','panorama_calibrate','ring_gate','ring_style'):
                signature.update(cli.with_name(k+'.py').read_bytes())
            for label,job in [('native',native),('student',budget),('protected',protected)]:
                path = root/job/'predictions.bbox.json'
                info = read(root/job/'done.json')
                h = sha256(path.read_bytes())
                check(info['job']['seed']==seed and h.hexdigest()==info['predictions_sha256'] and
                      info['input_sha256']==read(root/budget/'done.json')['input_sha256'],'wrong cached student')
                signature.update(h.digest())
                cmd.extend(['--'+label,str(path)])
            out = root/('ringcheck_'+signature.hexdigest()[:16]+'_'+name+'.json')
            if not out.exists():
                subprocess.run([*cmd,'--output',str(out)],cwd=ROOT,check=True)
            reference = root/name/'predictions.bbox.json'
            pin = sha256(reference.read_bytes()).hexdigest()
            check(pin==read(root/name/'audit.json')['predictions_sha256'],'changed prediction')
            rows = read(out)
            score,pixel = compare(rows,read(reference))
            report.append(dict(job=name,seed=seed,method=method,images=len({r['image_id']for r in rows}),
                rows=len(rows),max_score_error=score,max_pixel_error=pixel,reference=pin,
                inputs=signature.hexdigest(),sha256=sha256(out.read_bytes()).hexdigest(),gate=MODEL))
            table(root/'ring_validation.csv',report)
            print(name,len(rows),score,pixel,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(**vars(cli.parse_args()))
