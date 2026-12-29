"""Bounded foreground SSH transport and one isolated GPU job on in122."""
import argparse
from datetime import datetime
import fcntl
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile

from gate import EXPERIMENT, UUIDS, Ownership, validate_job, evidence_limit

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ENV = dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
           TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
           PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1')
GIB = 1 << 30


def stamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def dump(p, value):
    pending=p.with_suffix(p.suffix+'.partial')
    pending.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    pending.replace(p)


def load(p):
    return json.loads(p.read_bytes())


def cards():
    snapshot=subprocess.check_output(['nvidia-smi','-q','-x'],timeout=10,stderr=subprocess.DEVNULL)
    result={}
    for index,g in enumerate(ET.fromstring(snapshot).findall('gpu')):
        uuid=g.findtext('uuid')
        p=g.find('processes')
        state='unknown'
        if (0<=index<len(UUIDS) and uuid==UUIDS[index] and
                g.findtext('compute_mode','').lower()=='default' and p is not None):
            if len(p):
                try:
                    owner_ids=[os.stat('/proc/'+str(int(proc.findtext('pid')))).st_uid for proc in p]
                    state='own' if all(x==os.getuid() for x in owner_ids) else 'other'
                except (ValueError,TypeError,OSError):
                    state='other'
            elif (p.text or '').strip() in ('','None'):
                state='free'
        result[index]=dict(uuid=uuid,state=state,mem=g.findtext('fb_memory_usage/used'),
                           utilization=g.findtext('utilization/gpu_util'))
    return result


def resolve_output(tag):
    if not EXPERIMENT.fullmatch(tag) or not tag.startswith('erp_tiny_'):
        raise ValueError('bad experiment path')
    directory=ROOT/'work_dirs'/tag
    if (directory.resolve()!=Path('/home/longdonghai/ERP-OVDET')/tag or
            not directory.is_dir() or directory.stat().st_uid!=os.getuid()):
        raise ValueError('unexpected storage')
    return directory


def alive(pid):
    try:
        return Path('/proc',str(pid),'stat').read_text().split(') ')[1][0]!='Z'
    except (OSError,IndexError):
        return False


def report(folder):
    record=load(folder/'run.json')
    if (folder/'exit.json').is_file():
        record.update(load(folder/'exit.json'))
    elif alive(record['pid']):
        record['state']='running'
    else:
        record['state']='lost'
    last=folder/'progress.json'
    if last.is_file():
        record['progress']=load(last)
    return record


def evidence(folder):
    job=load(folder/'settings.json')
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(folder.rglob('*')):
            if not p.is_file() or p.is_symlink() or p.suffix not in ('.log','.json','.py','.txt','.csv','.gz','.npz'):
                continue
            name=p.relative_to(folder).as_posix()
            if p.stat().st_size>evidence_limit(job,name):
                raise ValueError('oversize record '+p.name)
            # The diagnostic cache is already compressed.
            kind=zipfile.ZIP_STORED if name=='view_stages.npz' else zipfile.ZIP_DEFLATED
            z.write(p,name,compress_type=kind)
    if len(buf.getbuffer())>evidence_limit(job):
        raise ValueError('record budget')
    return buf.getvalue()


def verify_sources(manifest):
    if not isinstance(manifest,dict) or not 1<=len(manifest)<150:
        raise ValueError('missing file manifest')
    for name,expected in manifest.items():
        file=ROOT/name
        if (not name.startswith(('tools/erp_tiny/','configs/baron/ov_erp/tiny/','ovdet/')) or
                not file.resolve().is_relative_to(ROOT) or not file.is_file() or
                sha256(file.read_bytes()).hexdigest()!=expected):
            raise ValueError('changed source '+name)


def execute(root, index, tag, lock):
    # The queue can disconnect after launching a child. The child holds the same file lock.
    folder=root/tag
    j=load(folder/'settings.json')
    validate_job(j)
    gpu=UUIDS[index]
    start=stamp()
    rec=dict(id=tag,action=j['action'],gpu=index,uuid=gpu,pid=os.getpid(),
             started=start,settings_sha=sha256((folder/'settings.json').read_bytes()).hexdigest())
    dump(folder/'run.json',rec)
    rc=1
    try:
        if cards()[index]['state']!='free':
            rc=75
            return rc
        env=dict(os.environ,**{})
        env.update(ENV)
        env.update(CUDA_VISIBLE_DEVICES=gpu,PATH=str(Path(sys.executable).parent)+':'+env['PATH'],
                   TMPDIR=str(root/'cache'),TORCH_HOME=str(root/'cache/torch'))
        cmd=[sys.executable,'-Bu',str(HERE/'experiment.py'),'--job',str(folder/'settings.json')]
        print(start,j,'physical_gpu',index,flush=True)
        # The timeout governs our own process group only.
        rc=subprocess.run(['timeout','--kill-after=65s',str(min(70*3600,j['minutes']*60))+ 's',*cmd],
                          cwd=ROOT,env=env,pass_fds=(lock,)).returncode
        return rc
    finally:
        # One last live sample distinguishes a late third-party process from our own completion.
        try:
            release=cards()[index]['state']
        except Exception:
            release='unknown'
        if rc==0 and not (folder/'done.json').is_file():
            rc=90
        final=dict(state='done' if rc==0 else 'raced' if rc==75 else 'failed',rc=rc,
                   finished=stamp(),ended=time.time(),release=release)
        dump(folder/'exit.json',final)
        print(final,flush=True)


class Worker:
    def __init__(self,directory):
        self.out=directory
        self.watch=Ownership()
        self.cards={}
        self.jobs={}
        self.current=None
        self.finish=None
        self.eligible=[]
        self.last=0
        self.known=None
        self.session=open(self.out/'.controller','a')
        fcntl.flock(self.session,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (self.out/'cache').mkdir(exist_ok=True)
        self.rebuild()
        if self.current:
            self.watch.note_job(self.jobs[self.current]['gpu'],self.current,resumed=True)

    def rebuild(self):
        records={}
        for p in self.out.glob('*/run.json'):
            if EXPERIMENT.fullmatch(p.parent.name):
                records[p.parent.name]=report(p.parent)
        self.jobs=records
        live=[key for key,r in records.items() if r['state']=='running']
        if len(live)>1:
            raise ValueError('concurrent jobs in one runner')
        self.current=live[0] if live else None

    def scan(self):
        self.rebuild()
        self.cards=cards()
        now=time.monotonic()
        active=None
        if self.current:
            row=self.jobs[self.current]
            active=(row['gpu'],self.current)
            if self.cards[row['gpu']]['state']=='own':
                self.known=active
        self.finish=None
        if not active and self.known:
            prior=self.jobs.get(self.known[1],{})
            if (prior.get('state')=='done' and prior.get('release') in ('free','own')
                    and 0<=time.time()-prior.get('ended',0)<15):
                self.finish=self.known
        self.eligible=self.watch.observe(self.cards,now,active,self.finish)
        self.last=now

    def status(self,seconds):
        self.scan()
        until=time.monotonic()+min(int(seconds),90)
        while self.current and time.monotonic()<until:
            folder=self.out/self.current
            if (folder/'exit.json').is_file() or not alive(self.jobs[self.current]['pid']):
                break
            time.sleep(.32)
            if time.monotonic()-self.last>=8:
                self.scan()
        if seconds:
            self.scan()
        waits={i:self.watch.delayed(i,self.last) for i in self.cards}
        return dict(host_time=stamp(),jobs=self.jobs,active=self.current,ready=self.eligible,
                    finished_gpu=self.finish[0] if self.finish else None,gpus=self.cards,waits=waits,
                    disk_gib=round(shutil.disk_usage(self.out).free/GIB,2),
                    source_gib=round(shutil.disk_usage(ROOT).free/GIB,2))

    def start(self,job,index,manifest):
        validate_job(job)
        if not isinstance(index,int) or index not in self.eligible or time.monotonic()-self.last>12:
            return 'retry'
        verify_sources(manifest)
        tag=job['id']
        folder=self.out/tag
        if folder.exists():
            return 'exists'
        with open(self.out/'.serial','a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                return 'locked'
            self.scan()
            if index not in self.eligible or self.current:
                return 'busy'
            if shutil.disk_usage(self.out).free<6*GIB:
                return 'disk'
            folder.mkdir()
            dump(folder/'settings.json',job)
            dump(folder/'manifest.json',manifest)
            with open(folder/'console.log','xb') as out:
                proc=subprocess.Popen([sys.executable,'-Bu',__file__,'--tag',self.out.name,
                    '--single',tag,'--index',str(index),'--lock',str(lock.fileno())],
                    cwd=ROOT,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                    pass_fds=(lock.fileno(),),start_new_session=True,env={**os.environ,**ENV})
                for _ in range(100):
                    if (folder/'run.json').is_file():
                        return 'started'
                    if proc.poll() is not None:
                        break
                    time.sleep(.035)
            return 'check_start'

    def dispatch(self,p):
        if p['op']=='status':
            return self.status(p.get('wait',0))
        if p['op']=='start':
            return self.start(p['job'],p['gpu'],p['manifest'])
        if p['op']=='archive':
            key=p['id']
            if key not in self.jobs or not EXPERIMENT.fullmatch(key) or self.jobs[key]['state']=='running':
                raise ValueError('unavailable job')
            return evidence(self.out/key)
        if p['op']=='requeue':
            key=p['id']
            if key not in self.jobs or self.jobs[key]['state']!='raced':
                raise ValueError('can only requeue a raced startup')
            if (self.out/key/'done.json').exists() or list((self.out/key).glob('**/*.pth')):
                raise ValueError('unexpected files in raced launch')
            (self.out/key).rename(self.out/('attempt-'+key+'-'+str(time.time_ns())))
            self.watch=Ownership()
            self.known=None
            return 'retained'
        raise ValueError('unknown operation')


def reply(data):
    content=b''
    if isinstance(data,bytes):
        content=data
        data={'size':len(content),'digest':sha256(content).hexdigest()}
    sys.stdout.buffer.write(json.dumps(data,allow_nan=False,separators=(',',':')).encode()+b'\n')
    if content:
        sys.stdout.buffer.write(content)
    sys.stdout.buffer.flush()


if __name__=='__main__':
    os.umask(0o077)
    ap=argparse.ArgumentParser()
    ap.add_argument('--tag',required=True)
    ap.add_argument('--single')
    ap.add_argument('--index',type=int)
    ap.add_argument('--lock',type=int)
    args=ap.parse_args()
    work=resolve_output(args.tag)
    if args.single:
        if not EXPERIMENT.fullmatch(args.single):
            raise SystemExit(64)
        sys.exit(execute(work,args.index,args.single,args.lock))
    worker=Worker(work)
    reply('ready')
    while select.select([sys.stdin],[],[],270)[0]:
        line=sys.stdin.buffer.readline(512*1024)
        if not line:
            break
        try:
            reply(worker.dispatch(json.loads(line)))
        except Exception as exc:
            reply({'error':type(exc).__name__+' '+str(exc)[:160]})
