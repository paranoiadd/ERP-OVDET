"""One-shot CPU audit of received results. This module never starts a detector or changes the queue."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import re

try:
    from . import audit, paired, proposal_audit, report, snapshot, support, verify_runs
    from .audit import check, read
except ImportError:
    import audit, paired, proposal_audit, report, snapshot, support, verify_runs
    from audit import check, read

KEY = re.compile(r'[a-z][a-z0-9_]{1,59}\Z')


def validate(recipe):
    check(set(recipe)=={'comparisons','slices','operating','vocabulary'},'unknown analysis group')
    for group in ('slices','operating','vocabulary'):
        keys = recipe[group]
        check(keys and all(KEY.fullmatch(k) for k in keys) and len(keys)==len(set(keys)),group+' keys')
    for candidate, refs in recipe['comparisons'].items():
        check(KEY.fullmatch(candidate) and refs and all(KEY.fullmatch(k) for k in refs) and
              len(refs)==len(set(refs)) and candidate not in refs,'invalid scene comparison')


def verified(path, a, b, left, right):
    if not path.exists():
        return False
    item = read(path)
    check((item['scope'],item['draws'],item['seed'],item['reference'],item['candidate'])==
          ('scene',2000,3407,a,b),'changed comparison identity '+path.name)
    for key in ('AP_s','AP50_s','AP50'):
        values = item['metrics'][key]
        expected = left['scores']['Novel_'+key], right['scores']['Novel_'+key]
        check(abs(values['reference']-expected[0])<1.e-6 and abs(values['candidate']-expected[1])<1.e-6
              and abs(values['delta']-(expected[1]-expected[0]))<1.e-6,'changed point estimate '+path.name)
    return True


def comparisons(base, recipe, only, complete):
    jobs = defaultdict(list)
    seen = {}
    count = 0
    order = {j['id']:i for i,j in enumerate(read(base/'plan.json')['queue'])} if only else {}
    for b, refs in recipe['comparisons'].items():
        for a in refs:
            if only and b!=only and a!=only:
                continue
            if not all((base/key/'audit.json').is_file() for key in (a,b)):
                # Some controls were scheduled after the improved model. Run the
                # pair when the second side arrives, retaining its original sign.
                other = b if a==only else a
                if only and not complete and (base/only/'audit.json').is_file():
                    if other in order and order[other]>order.get(only,len(order)):
                        continue
                    if other not in order and a==only and not (base/other/'done.json').exists():
                        continue
                check(not complete and not only, 'missing inputs for '+a+' and '+b)
                continue
            for k in (a,b):
                if k not in seen:
                    seen[k] = read(base/k/'audit.json')
            path = base/'comparisons'/f'{a}_vs_{b}_scene.json'
            if not verified(path,a,b,seen[a],seen[b]):
                jobs[a].append(b)
            count += 1
    for a, targets in jobs.items():
        paired.compare(base,a,targets,'scene',2000)
        for b in targets:
            path = base/'comparisons'/f'{a}_vs_{b}_scene.json'
            check(verified(path,a,b,seen[a],seen[b]),'missing comparison')
    print(count,'paired contrasts checked,',sum(map(len,jobs.values())),'new')


def panel(base, recipe, name, complete):
    keys = recipe[name]
    active = [k for k in keys if (base/k/'audit.json').is_file()]
    check(active and (not complete or len(active)==len(keys)), 'missing '+name+' results')
    if name in ('operating','vocabulary'):
        check(active[0]==keys[0],'cannot replace a missing reference')
    if name=='slices':
        try:
            from . import domains, reliability
        except ImportError:
            import domains, reliability
        domains.report(base,active)
        reliability.report(base,active)
    elif name=='operating':
        try:
            from . import operating
        except ImportError:
            import operating
        operating.run(base,active)
    else:
        try:
            from . import matched_vocab
        except ImportError:
            import matched_vocab
        matched_vocab.run(base,active)


def run(base, only=None, complete=False, panels=()):
    recipe = read(base/'review.json')
    validate(recipe)
    if panels:
        check(not only,'choose a single job or a full analysis panel')
        for name in panels:
            panel(base,recipe,name,complete)
        return
    scheduled = {j['id']:j for j in read(base/'plan.json')['queue']}
    if only:
        check(only in scheduled and KEY.fullmatch(only),'unplanned job')
        verified_run, meta = report.verify(base/only,{})
        check(verified_run.get('state')=='done' and verified_run.get('rc')==0
              and meta['job']==scheduled[only],'incomplete or changed run')
        verify_runs.check_archive(base,only)
    # A new GPU archive may arrive during COCO evaluation. Defer that job to
    # the next pass instead of treating the absent audit as a damaged archive.
    available = None
    if not only and not complete:
        available = {p.parent.name for p in base.glob('*/collected.json')}
        available.update(p.parent.name for p in base.glob('*/done.json') if p.parent.name not in scheduled)
    audit.collect(base,only)
    proposal_audit.analyze(base)
    report.report(base)
    support.report(base)
    snapshot.snapshot(base)
    if only:
        verify_runs.check_data(base/only,meta)
    else:
        verify_runs.reconcile(base,complete,available=available)
    comparisons(base,recipe,only,complete)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    one_or_all = cli.add_mutually_exclusive_group()
    one_or_all.add_argument('--only')
    one_or_all.add_argument('--complete',action='store_true')
    cli.add_argument('--panels',nargs='+',choices=('slices','operating','vocabulary'),default=())
    run(**vars(cli.parse_args()))
