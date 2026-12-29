"""Reproduce checked alternatives to the top-100 cutoff for scene comparisons."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

try:
    from .admission_replay import observations, predict, SETTINGS, DEFAULT, V2, digest, load_sector
    from .audit import check, read
    from .local_result import archive
except ImportError:
    from admission_replay import observations, predict, SETTINGS, DEFAULT, V2, digest, load_sector
    from audit import check, read
    from local_result import archive


def run(root,panel,jobs,methods):
    plan = {j['id']:j for j in read(root/'plan.json')['queue']}
    config = read(DEFAULT.parent/'admission.json')
    spec = config['panels'][panel]
    check(set(jobs)<=set(spec['jobs']) and set(methods)<=set(spec['methods']),'unknown export')
    sector,sha = load_sector(root/'sector_prior.json','sector',config['sector'])
    val = read(V2/'annotations/val_full.json')
    images = [{k:i[k] for k in ('id','width','height')} for i in val['images']]
    categories = [x['id'] for x in val['categories']]
    code = digest({n:sha256(Path(__file__).with_name(n+'.py').read_bytes()).hexdigest()
                   for n in ('admission_replay','admission','sector_prior','nested','quality','fusion')})
    with (root/('admission_'+panel+'.csv')).open(encoding='utf-8-sig') as f:
        records = {(r['job'],r['method']):r for r in csv.DictReader(f)}
    for name in jobs:
        bank,meta,coarse = observations(root,name,plan,images,categories,sector)
        for mode in methods:
            rec = records[name,mode]
            out,counts = predict(bank,sector.novel,SETTINGS[mode])
            proof = dict(code_sha256=code,sector_sha256=sha,input_sha256=meta['input_sha256'],
                         native_sha256=coarse['predictions_sha256'],reference_sha256=meta['predictions_sha256'],
                         windows_sha256=meta['windows_sha256'],output_sha256=digest(out))
            check(all(v==rec[k] for k,v in proof.items()) and all(v==int(rec[k]) for k,v in counts.items()),
                  'first pass and export do not agree')
            key = 'ad_'+name+'_'+mode
            audit = archive(root,key,name,mode,'同一组视图延后候选截断，'+mode,out,proof)
            for metric in ('Novel_AP','Novel_AP50','Base_AP50','Novel_AP_s','Novel_AP50_s'):
                col = metric[6:] if metric.endswith('_s') else metric
                check(abs(audit['scores'][metric]-float(rec[col]))<1.e-7,'different '+metric)
            print(key,counts['replacements'],flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--panel',choices=('main','transfer','seeds','continuation'),default='main')
    cli.add_argument('--jobs',nargs='+',required=True)
    cli.add_argument('--methods',nargs='+',required=True,choices=tuple(SETTINGS))
    run(**vars(cli.parse_args()))
