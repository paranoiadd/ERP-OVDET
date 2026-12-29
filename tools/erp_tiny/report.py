"""Write a human-readable ledger from jobs, without mixing in unverified scores."""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
import io
import json
import re
from statistics import median
from pathlib import Path


def read(p,default=None):
    return json.loads(p.read_bytes()) if p.is_file() else default or {}


def save(p,body,bom=False):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_bytes(body.encode('utf-8-sig' if bom else 'utf-8'))
    tmp.replace(p)


def csvdump(p,rows):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    save(p,f.getvalue(),True)


def verify(folder,live):
    if not (folder/'collected.json').is_file():
        return live,{}
    entry=read(folder/'run.json')
    entry.update(read(folder/'exit.json'))
    if sha256((folder/'settings.json').read_bytes()).hexdigest()!=entry['settings_sha']:
        raise ValueError('unexpected settings for '+folder.name)
    done=read(folder/'done.json') if entry.get('state')=='done' else {}
    if done and done['job']!=read(folder/'settings.json'):
        raise ValueError('executed settings differ from record')
    return entry,done


def when(r):
    return r.get('started','')


def elapsed(a,b):
    if not (a and b):
        return ''
    return round((datetime.fromisoformat(a)-datetime.fromisoformat(b)).total_seconds(),1)


def fixed(x,digits=2):
    return f'{x:.{digits}f}' if isinstance(x,(int,float)) else '—'


def timing(folder):
    log=folder/'console.log'
    if not log.exists():
        return '',None
    data=log.read_text(encoding='utf8',errors='replace')
    # MMEngine reports rolling averages. Omit startup and the partial final block.
    values=re.findall(r'Iter\((?:test|val)\)\s*\[\s*(\d+)/1228\].*?\btime:\s+([\d.]+)',data)
    steady=[float(value) for i,value in values if 100<=int(i)<=1200 and int(i)%50==0]
    mem=[int(x) for x in re.findall(r'\bmemory:\s+(\d+)',data)]
    return (round(1000*median(steady),2) if steady else ''),(max(mem) if mem else None)


def row(folder,job,record,done,seq,kind):
    state=record.get('state','pending')
    audit=read(folder/'audit.json') if state=='done' else {}
    if audit and done.get('predictions_sha256') and done['predictions_sha256']!=audit['predictions_sha256']:
        raise ValueError('audit is stale for '+folder.name)
    scores=audit.get('scores',{})
    slices=audit.get('slices',{})
    finished=record.get('finished','')
    progress=record.get('progress',{})
    if job.get('config')=='teacher':
        kind='训练集伪框'
    if job.get('profile') in ('base_probe','base_views'):
        kind='训练集多尺度缓存'
    if job.get('action')=='smoke':
        kind='训练短跑'
    description=job.get('description','')
    if not description and 'policy' in job:
        if job['policy']=='detail':
            description=job['detail']+' 单独推理'
        else:
            description=f"{job['coarse']} + {job['detail']}，{job['policy']}"
        if 'selector' in job:
            description+='，'+job['selector']
        if 'skip' in job:
            description+='，低分辨率跳过' if job['skip'] else '，所有图双尺度'
    typical,memory=timing(folder)
    maximum=max(done.get('peak_mib',0),memory or 0) or ''
    r=dict(order=seq,job=folder.name,group=kind,state=state,config=job.get('config',''),
           source=job.get('source',''),profile=job.get('profile',''),steps=job.get('steps',''),
           seed=job.get('seed',''),gpu=record.get('gpu',''),started=when(record),finished=finished,
           gap_s='',elapsed_s=elapsed(finished,when(record)),runtime_s=done.get('runtime',''),
           peak_mib=maximum,test_ms=typical,optimizer_updates=done.get('optimizer_updates',''),
           skipped_updates=done.get('skipped_steps',''),exit=record.get('rc',''),
           phase=progress.get('phase',''),completed_steps=progress.get('step',''),
           verified=int(bool(audit)),description=description)
    for prefix in ('Novel','Base'):
        for suffix in ('AP50','AP','AP75','AP_s','AP50_s','AR50_s','AP_m','AP_l'):
            key=f'{prefix}_{suffix}'
            r[key]=scores.get(key,'')
    for k in ('lt16','lt32','u8','8to16','16to32','ge32','coco_small','lt32_edge','lt32_outside'):
        r[k+'_match50']=slices.get(k,{}).get('match50','')
    for k in ('input_sha256','checkpoint_sha256','teacher_sha256','predictions_sha256','views_sha256','calibration_sha256','box_sha256','windows_sha256','supervision_sha256','window_sha256','sector_sha256','sector_size_sha256'):
        r[k]=done.get(k,audit.get(k,''))
    for name,fields in [('weight_stats',('mode','branch','rois','cls_rois','reg_rois','changed_human','calibration_sha256')),
                        ('bag_stats',('mode','eligible','replaced','seeds','seeds_after'))]:
        for field in fields:
            r[name+'_'+field]=done.get(name,{}).get(field,'')
    r.update(boxes=done.get('boxes',audit.get('boxes','')),loss=done.get('loss',''),
             logs=folder.name+'/console.log' if (folder/'console.log').exists() else '')
    return r


def report(root):
    plan=read(root/'plan.json')
    status=read(root/'live.json')
    states={'running':'进行中','done':'已完成','pending':'待执行','failed':'失败','lost':'中断','raced':'重新等卡'}
    planned={j['id']:j for j in plan['queue']}
    rows=[row(root/'reference',dict(description='原始 90k 固定终点'),dict(state='done'),{},0,'原始整图')]
    for i,(name,job) in enumerate(planned.items(),1):
        folder=root/name
        record,done=verify(folder,status.get('jobs',{}).get(name,{}))
        if done and done['job']!=job:
            raise ValueError('planned settings changed after execution for '+name)
        kind='微调后整图' if job['action']=='train' else '整图推理'
        if job['config'].startswith('fresh_'):
            kind='完整训练'
        if job['profile'].startswith(('flat','belt','roll','tall','pad','visible')):
            kind='仅局部窗口'
        if job['profile'].startswith('lat_'):
            kind='纬度采样单次推理'
        if job['profile'].startswith(('combo','route')):
            kind='端到端多视图'
        rows.append(row(folder,job,record,done,i,kind))
    for file in sorted(root.glob('*/done.json')):
        if file.parent.name in planned or file.parent.name=='reference':
            continue
        meta=read(file)
        if not (file.parent/'audit.json').is_file() or 'job' not in meta:
            continue
        kind='外部教师推理' if meta.get('external_teacher') else '学生预测融合'
        if meta.get('full_compute_replay'):
            kind='选择性推理回放'
        if meta.get('cpu_prior'):
            kind='原始视图 CPU 校准回放'
        if meta.get('local_replay'):
            kind='学生原始候选回放' if not meta.get('external_teacher') else '外部教师预测回放'
            if meta.get('extra_model'):
                kind+=' + '+meta['extra_model']
        if meta.get('two_students'):
            kind='双权重离线诊断'
        rows.append(row(file.parent,meta['job'],dict(state='done'),meta,'',kind))
    ran=sorted([r for r in rows if r['started']],key=when)
    for old,new in zip(ran,ran[1:]):
        new['gap_s']=elapsed(new['started'],old['finished'])
    csvdump(root/'jobs.csv',rows)
    done=sum(r['state']=='done' for r in rows if r['job'] in planned)
    verified=sum(r['verified'] for r in rows)
    title=['# ERP v2 小目标实验记录','',
        f"记录截至 {status.get('host_time','尚未采样')}。单卡任务完成 {done}/{len(planned)}，含原始基线与离线对照共 {verified} 组预测通过独立复算。",
        '', '[队列配置](plan.json) · [运行记录和校验值](jobs.csv) · [全部复算指标](metrics.csv) · [切换事件](events.log)',
        '', '## 单卡执行顺序','',
        '| 序号 | 任务 | 说明 | 状态 | GPU | 开始 | 结束 | 间隔秒 | 峰值 MiB |',
        '| ---: | --- | --- | --- | ---: | --- | --- | ---: | ---: |']
    for r in rows[1:1+len(planned)]:
        key=r['job']
        status_text=states.get(r['state'],r['state'])
        if r['state']=='running' and r['phase']:
            status_text+=f" {r['phase']} {r['completed_steps']}"
        if r['logs']:
            key=f"[{key}]({r['logs']})"
        title.append(f"| {r['order']} | {key} | {r['description']} | {status_text} | {r['gpu']} | "
                     f"{r['started'][5:19].replace('T',' ')} | {r['finished'][5:19].replace('T',' ')} | "
                     f"{r['gap_s']} | {r['peak_mib']} |")
    title+=['','间隔按前一个任务退出到后一个任务启动计算，精度为秒。启动后还需加载模型。峰值取 PyTorch 张量显存报告和日志显存中的最大值。jobs.csv 中 test_ms 为跳过首段后的验证耗时，取每 50 张滚动均值的中位数。',
            '', '## 验证结果','',
            '全表为百分数。APₛ 按原图目标面积使用 COCO 小目标区间，AP50ₛ 固定 IoU 为 0.50。短边按 1333 × 800 等比缩放后的尺寸分组，命中率采用同类一对一匹配，和 AP 是不同指标。',
            '', '学生检测器都沿用有新类词表的训练集教师监督。表中外部教师组还使用了验证图上的教师预测。仅局部窗口组不包含全图上下文。离线融合和回放时预先计算了全部候选视图，实际速度应看端到端复验。', '',
            '原图小目标共有 2,346 个，覆盖 15 个新类。床、沙发和风扇没有落入该面积范围，因此没有这三个类别的 APₛ。原生缩放短边小于 16 像素的目标共有 2,311 个，小于 32 像素的有 3,796 个。']
    keys=['Novel_AP50','Novel_AP','Novel_AP_s','Novel_AP50_s','Base_AP50','lt16_match50','lt32_match50','ge32_match50']
    groups=list(dict.fromkeys(r['group'] for r in rows if r['verified']))
    for group in groups:
        title+=['',f'### {group}','',
            '| 任务 | Novel AP50 | Novel AP | Novel APₛ | Novel AP50ₛ | Base AP50 | <16 命中 | <32 命中 | ≥32 命中 | 说明 |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
        for r in rows:
            if r['group']==group and r['verified']:
                title.append('| ['+r['job']+']('+r['job']+'/audit.json) | '+' | '.join(fixed(r[k]) for k in keys)+' | '+r['description']+' |')
    title+=['','筛选和复验均在相同的 1,228 张验证图上进行。数据存在跨集合近重复和使用标注换缝的已知限制。结果用于本轮探索，尚无独立测试集证据。','']
    save(root/'RUNS.md','\n'.join(title))
    print(done,'queue jobs completed,',verified,'audited prediction sets')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    report(parser.parse_args().root)
