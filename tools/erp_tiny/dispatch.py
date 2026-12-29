"""Foreground queue on Windows. Never sends portal credentials to the GPU host."""
import argparse
from datetime import datetime
from hashlib import sha256
import io
import json
import msvcrt
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from gate import UUIDS, validate_job, EXPERIMENT, evidence_limit

ROOT=Path(__file__).resolve().parents[2]
REMOTE='/data0/longdonghai/project/ERP-OVDET'
PY='/data0/longdonghai/.conda/envs/yolo-world/bin/python'
FOLDER=Path(__file__).resolve().parent


def digest(b):
    return sha256(b).hexdigest()


def atomic(p, data):
    if not isinstance(data,bytes):
        data=(json.dumps(data,indent=2,ensure_ascii=False)+'\n').encode('utf-8')
    tmp=p.with_suffix(p.suffix+'.part')
    tmp.write_bytes(data)
    tmp.replace(p)


def load(p):
    return json.loads(p.read_bytes())


def stamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


class Connection:
    p=None
    def __init__(self,tag):
        self.tag=tag

    def close(self):
        if self.p:
            p,self.p=self.p,None
            try:
                p.stdin.close()
                p.wait(timeout=3)
            except (OSError,subprocess.TimeoutExpired):
                pass

    def receive(self,limit=None):
        line=self.p.stdout.readline()
        if not line:
            err=self.p.stderr.read().decode('utf-8','replace')
            self.close()
            raise ConnectionError(err[-160:])
        data=json.loads(line)
        if isinstance(data,dict) and 'error' in data:
            raise RuntimeError(data['error'])
        if isinstance(data,dict) and 'digest' in data:
            if not 0<data['size']<=(evidence_limit({}) if limit is None else limit):
                raise RuntimeError('unexpected evidence size')
            blob=self.p.stdout.read(data['size'])
            if digest(blob)!=data['digest']:
                self.close()
                raise ConnectionError('partial record')
            return blob
        return data

    def request(self,op,*,archive_job=None,**kwargs):
        if self.p is None or self.p.poll() is not None:
            self.close()
            checks=' && '.join('echo "'+digest((FOLDER/name).read_bytes())+'  tools/erp_tiny/'+name+
                               '" | sha256sum -c --quiet -' for name in ['worker.py','gate.py'])
            cmd=('cd '+REMOTE+' && '+checks+' && env CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 '+
                 PY+' -Bu tools/erp_tiny/worker.py --tag '+self.tag)
            self.p=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-o',
                'ServerAliveInterval=12','-o','ServerAliveCountMax=3','in122',cmd],cwd=ROOT,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            if self.receive()!='ready':
                raise ConnectionError('controller unavailable')
        self.p.stdin.write(json.dumps(dict(op=op,**kwargs),ensure_ascii=True).encode('ascii')+b'\n')
        self.p.stdin.flush()
        return self.receive(evidence_limit(archive_job or {}) if op=='archive' else None)


def archive(link,base,key,planned=None):
    dest=base/key
    dest.mkdir(exist_ok=True)
    blob=link.request('archive',id=key,archive_job=planned)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        if z.testzip() is not None or sum(s.file_size for s in z.infolist())>480*(1<<20):
            raise ValueError('invalid job proof')
        job=json.loads(z.read('settings.json'))
        rc=json.loads(z.read('exit.json'))
        if job['id']!=key or rc['state']=='running' or digest(z.read('settings.json'))!=json.loads(z.read('run.json'))['settings_sha']:
            raise ValueError('unexpected proof identity')
        if rc['state']=='done' and ('done.json' not in z.namelist() or rc['rc']!=0):
            raise ValueError('incomplete run')
        if planned is not None and job!=planned:
            raise ValueError('record does not match local plan')
        if len(set(z.namelist()))!=len(z.namelist()):
            raise ValueError('duplicate archive member')
        stage_sha=None
        if rc['state']=='done' and job.get('save')=='view_stages':
            stage_sha=json.loads(z.read('done.json')).get('view_stages_sha256')
            if not stage_sha or 'view_stages.npz' not in z.namelist():
                raise ValueError('missing view stage cache')
        for n in z.namelist():
            if z.getinfo(n).file_size>evidence_limit(planned or {},n):
                raise ValueError('oversize archive member')
            out=(dest/n).resolve()
            if ('\\' in n or ':' in n or not out.is_relative_to(dest.resolve()) or
                    out.suffix not in ('.json','.py','.log','.txt','.csv','.npz','.gz')):
                raise ValueError('unexpected archive member')
            out.parent.mkdir(parents=True,exist_ok=True)
            raw=z.read(n)
            if n=='view_stages.npz' and stage_sha and digest(raw)!=stage_sha:
                raise ValueError('view stage cache digest mismatch')
            atomic(out,raw)
            del raw
    atomic(base/(key+'.zip'),blob)
    atomic(dest/'collected.json',dict(sha256=digest(blob),size=len(blob),stamp=stamp()))


def driver(base,link):
    sys.path.insert(0,str(base))
    import ops_local
    name,client=ops_local.make_portal()
    retry=wait=0
    last_msg=None
    last_tick=None
    last_check=0
    def event(msg):
        line=stamp()+' '+msg
        with (base/'events.log').open('a',encoding='utf8') as f:
            f.write(line+'\n')
        print(line,flush=True)

    def change(msg):
        nonlocal last_msg
        if last_msg!=msg:
            event(msg)
        last_msg=msg

    try:
        while True:
            try:
                s=link.request('status',wait=wait)
                wait=0
                atomic(base/'live.json',s)
                plan=load(base/'plan.json')
                tasks=[validate_job(j) for j in plan['queue']]
                ids=[j['id'] for j in tasks]
                if len(ids)!=len(set(ids)):
                    raise ValueError('repeated jobs')
                remaining=datetime.fromisoformat(plan['stop']).timestamp()-time.time()
                jobs=s['jobs']
                running=s['active']
                failed=[k for k,r in jobs.items() if r['state'] in ('lost','failed') and k not in plan.get('reviewed',[])]
                pending=next((j for j in tasks if j['id'] not in jobs),None)
                raced=[k for k in ids if jobs.get(k,{}).get('state')=='raced']
                if raced and not running:
                    for k in raced:
                        event('CONTENTION '+k+' '+link.request('requeue',id=k))
                    continue
                if running:
                    r=jobs[running]
                    progress=r.get('progress',{})
                    tick=(running,progress.get('phase'),progress.get('step',0)//500)
                    if tick!=last_tick:
                        event('RUN '+running+' gpu='+str(r['gpu'])+' '+str(progress)[:360])
                        last_tick=tick
                    wait=42
                    last_msg=None
                elif failed:
                    change('ATTENTION '+','.join(failed))
                elif pending and remaining>=pending['minutes']*60:
                    if s['ready'] and s['disk_gib']>=6:
                        try:
                            index,info=ops_local.check(client,name,s['ready'],pending['minutes'],s['finished_gpu'],UUIDS)
                        except Exception as exc:
                            info='portal unavailable '+type(exc).__name__
                            index=None
                        if index is not None:
                            package=load(base/'artifacts.json')
                            if not package or any(digest((ROOT/k).read_bytes())!=h for k,h in package.items()):
                                raise ValueError('changed local files')
                            result=link.request('start',job=pending,gpu=index,manifest=package)
                            event('LAUNCH '+pending['id']+' gpu='+str(index)+' '+str(info)+' '+result)
                            if result in ('started','check_start'):
                                last_check=0
                                continue
                        else:
                            change('WAIT '+str(info))
                    else:
                        free=[i for i,c in s['gpus'].items() if c['state']=='free']
                        change('WAIT '+pending['id']+' '+('disk' if s['disk_gib']<6 else
                               'idle minute '+','.join(free) if free else 'active processes or unavailable'))
                elif pending:
                    change('BOUND no budget for '+pending['id'])
                else:
                    change('READY '+str(len(ids))+' proposed jobs recorded')
                # Submission takes precedence over proof retrieval, which can run
                # during the next job and never owns a GPU.
                for key,row in jobs.items():
                    if row['state'] in ('done','failed') and not (base/key/'collected.json').is_file():
                        archive(link,base,key,next((j for j in tasks if j['id']==key),None))
                        event('RECORDED '+key+' state='+row['state'])
                if not running and not failed and not pending and plan['final']:
                    event('FINISHED all records received')
                    return 0
                if not running and remaining<0:
                    event('BOUND queue window ended')
                    return 2
                if time.monotonic()-last_check>=600:
                    event('STATUS '+str({k:v['state'] for k,v in s['gpus'].items()})+
                          ' available_GiB='+str(s['disk_gib']))
                    last_check=time.monotonic()
                if not running:
                    time.sleep(3.5 if pending or s['ready'] else 5)
                retry=0
            except (OSError,subprocess.TimeoutExpired,ValueError,RuntimeError,zipfile.BadZipFile) as exc:
                wait=0
                retry+=1
                if isinstance(exc,(OSError,subprocess.TimeoutExpired)):
                    link.close()
                if retry<=3 or retry%15==0:
                    event('RETRY '+str(exc)[:200])
                if retry>4 and isinstance(exc,(ValueError,RuntimeError)):
                    return 5
                time.sleep(min(40,3*retry))
    finally:
        client.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tag',required=True)
    ap.add_argument('--check',action='store_true')
    a=ap.parse_args()
    if not EXPERIMENT.fullmatch(a.tag) or not a.tag.startswith('erp_tiny_'):
        raise ValueError('bad tag')
    folder=ROOT/'work_dirs'/a.tag
    connection=Connection(a.tag)
    with (folder/'.driver.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if a.check:
                print(connection.request('status'))
            else:
                sys.exit(driver(folder,connection))
        finally:
            connection.close()
