"""Follow a single submitted 90k run through the existing queue's finite time limit."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import time
from zipfile import ZipFile

try:
    from .resume90 import history, read, require, revised
except ImportError:
    from resume90 import history, read, require, revised


ROOT = Path(__file__).resolve().parents[2]
REMOTE = '/data0/longdonghai/project/ERP-OVDET'
JOBS = ('f_dense_focus','f_dense','f_micro_focus','f_focus')


def pin(base, name, step):
    require(name in JOBS and re.fullmatch('erp_tiny_[0-9]{8}_[0-9]{4}',base.name)
            and step in range(10000,90000,10000), 'unexpected checkpoint selection')
    path = f'{REMOTE}/work_dirs/{base.name}/{name}/iter_{step}.pth'
    command = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12','in122',
               f'test -f {path} && test ! -L {path} && sha256sum {path}']
    response = subprocess.run(command,capture_output=True,text=True,timeout=60)
    if response.returncode == 1:
        return None
    response.check_returncode()
    digest, actual = response.stdout.strip().split()
    require(actual == path and re.fullmatch('[a-f0-9]{64}',digest),'invalid remote checkpoint digest')
    return digest


def proof(base, name):
    folder = base / name
    receipt = read(folder/'collected.json')
    archive = base / (name+'.zip')
    require(archive.stat().st_size == receipt['size'] and
            sha256(archive.read_bytes()).hexdigest() == receipt['sha256'], 'archive mismatch')
    with ZipFile(archive) as z:
        require(z.testzip() is None, 'incomplete original record')
        for file in ['settings.json','exit.json','run.json','manifest.json']:
            require(z.read(file) == (folder/file).read_bytes(), 'changed run record '+file)
        for file in list(folder.glob('*/vis_data/scalars.json')) + list(folder.glob('curve/*.gz')):
            require(z.read(file.relative_to(folder).as_posix()) == file.read_bytes(), 'changed partial validation')
    return receipt['sha256']


def continue_timeout(base, name, lookup=pin):
    require(name in JOBS, 'not an eligible experiment')
    parent = base/name
    result = read(parent/'exit.json')
    if result['state']=='done' and result['rc']==0:
        print(name,'finished, no change')
        return None
    require(result['state']=='failed' and result['rc']==124, 'unexpected failure requires review')
    old = (base/'plan.json').read_bytes()
    plan = json.loads(old)
    require(name not in plan.get('reviewed',[]), 'already reviewed')
    proof(base,name)
    for step in range(80000,0,-10000):
        if not (parent/'curve'/f'iter_{step}.bbox.json.gz').is_file():
            continue
        try:
            history(parent,step)
        except (OSError,ValueError,EOFError):
            continue
        digest = lookup(base,name,step)
        if digest:
            break
    else:
        raise ValueError('no complete validation with a surviving checkpoint')
    # Reserve 90 minutes for restoring and replaying dataloader state plus
    # 115 minutes per remaining 10k steps. The worker still enforces its own timeout.
    minutes = 90+115*((90000-step)//10000)
    edited = revised(plan,base,name,step,digest,minutes)
    data = (json.dumps(edited,ensure_ascii=False,indent=2)+'\n').encode()
    require(old==(base/'plan.json').read_bytes(), 'another change to the queue')
    pending = base/(name+'_resume.next')
    with pending.open('xb') as f:
        f.write(data)
    pending.replace(base/'plan.json')
    print(name,'verified timeout, resume from',step,'limit',minutes,'minutes',digest,flush=True)
    return edited


def follow(base,name):
    job, = [j for j in read(base/'plan.json')['queue'] if j['id']==name]
    require(name in JOBS and job['steps']==90000 and job['source']=='soco', 'wrong task')
    start = time.monotonic()
    while not (base/name/'collected.json').is_file():
        live=read(base/'live.json')
        status=live['jobs'].get(name)
        require(status and status['state'] in ('running','done','failed'),'job is not live')
        began=datetime.fromisoformat(status['started'])
        bound=(datetime.now().astimezone()-began).total_seconds()
        require(bound<job['minutes']*60+900 and time.monotonic()-start<job['minutes']*60+900,
                'timed out awaiting the archived record')
        require(time.time()-(base/'live.json').stat().st_mtime<480,'stale queue, review first')
        time.sleep(4)
    return continue_timeout(base,name)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('name',choices=JOBS)
    args=ap.parse_args()
    if not re.fullmatch('erp_tiny_[0-9]{8}_[0-9]{4}',args.tag):
        ap.error('invalid queue tag')
    folder=ROOT/'work_dirs'/args.tag
    follow(folder,args.name)
