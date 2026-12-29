"""Export auditable CPU predictions, distinct from a submitted detector run."""
from hashlib import sha256
import json
from pathlib import Path
import re

try:
    from .audit import check, one, read, save
except ImportError:
    from audit import check, one, read, save


def archive(root,key,parent,mode,label,rows,proof,*,extra_model='',external=False):
    pattern = '[a-z][a-z0-9_]{1,59}'
    check(re.fullmatch(pattern,key) and re.fullmatch(pattern,parent) and key!=parent,'bad export name')
    planned = {x['id'] for x in read(root/'plan.json')['queue']}
    check(key not in planned and key!='reference','export overlaps a detector')
    before = read(root/parent/'done.json')
    reference = before['predictions_sha256']
    check(reference==read(root/parent/'audit.json')['predictions_sha256']==
          sha256((root/parent/'predictions.bbox.json').read_bytes()).hexdigest(),'different source')
    raw = json.dumps(rows,allow_nan=False,separators=(',',':')).encode()
    digest = sha256(raw).hexdigest()
    job = dict(id=key,profile=mode,source=parent,description=label,config='cpu_replay',
               seed=before['job'].get('seed',''))
    info = dict(job=job,extra_model=extra_model,external_teacher=external,local_replay=True,
                reference_sha256=reference,predictions_sha256=digest,proof=proof,boxes=len(rows))
    if 'input_sha256' in before:
        info['input_sha256'] = before['input_sha256']
    folder = root/key
    path = folder/'predictions.bbox.json'
    folder.mkdir(exist_ok=True)
    check(not (folder/'run.json').exists() and not (folder/'settings.json').exists(),'not an offline run')
    if (folder/'done.json').exists():
        check(read(folder/'done.json')==info,'different export metadata')
    if path.exists():
        check(path.read_bytes()==raw,'different prediction bytes')
    else:
        check(not (folder/'audit.json').exists(),'missing predictions')
        save(path,raw)
    if not (folder/'audit.json').exists():
        one(root,folder,path,info)
    audit = read(folder/'audit.json')
    check(audit['predictions_sha256']==digest and audit['job']==job,'different archived output')
    save(folder/'done.json',info)
    return audit
