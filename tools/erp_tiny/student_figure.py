"""Draw the audited, single-seed path from the native baseline to late protected selection."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

try:
    from .audit import check, read, table
    from .plots import BLUE, GRID, INK, NEG, POS, SUB, plt, save, setup
    from .review import verified
except ImportError:
    from audit import check, read, table
    from plots import BLUE, GRID, INK, NEG, POS, SUB, plt, save, setup
    from review import verified


JOBS = ('n90','y_base_band_joint','y_focus_band_joint','y_frames_band_joint',
        'ad_y_frames_band_joint_sector_only','ad_y_frames_band_joint_protected')
LABELS = ('多视图融合与分流','加密监督和引导裁剪','恢复图片，整图微调 4k',
          '按方向校准分数','推迟截断，保留已知类','全流程相对原版')
METRICS = [('AP_s','小目标 AP',(-.6,4.3),[0,1,2,3,4]),
           ('AP50_s','小目标 AP50',(-4.6,13),[-4,0,4,8,12]),
           ('AP50','全部尺寸 AP50',(-1.8,7.8),[-1,0,2,4,6])]


def points(root):
    records = {k:read(root/k/'audit.json') for k in JOBS}
    for k,record in records.items():
        info = read(root/k/'done.json')
        check(int(record['job']['seed'])==3407 and not info.get('external_teacher',False)
              and not info.get('extra_model') and info['predictions_sha256']==record['predictions_sha256'],
              'not the expected student')
    rows = []
    for label,(a,b) in zip(LABELS,[*zip(JOBS,JOBS[1:]),(JOBS[0],JOBS[-1])]):
        left,right = a,b
        path = root/'comparisons'/f'{left}_vs_{right}_scene.json'
        if not path.exists():
            left,right = b,a
            path = root/'comparisons'/f'{left}_vs_{right}_scene.json'
        check(verified(path,left,right,records[left],records[right]),'missing contrast')
        metrics = read(path)['metrics']
        for name,_,limits,_ in METRICS:
            item = metrics[name]
            before,after = [records[k]['scores']['Novel_'+name] for k in (a,b)]
            lo,hi = item['interval']
            if a!=left:
                lo,hi = -hi,-lo
            check(limits[0]<=lo<=hi<=limits[1] and limits[0]<=after-before<=limits[1],
                  'expand plotting bounds')
            rows.append(dict(stage=label,reference=a,candidate=b,metric=name,before=before,
                             after=after,delta=after-before,low=lo,high=hi,record=path.name))
    for name,*_ in METRICS:
        diffs = [r['delta'] for r in rows if r['metric']==name]
        check(len(diffs)==6 and np.isclose(sum(diffs[:-1]),diffs[-1]),'changes do not telescope')
    return rows


def draw(root):
    setup()
    rows = points(root)
    table(root/'student_effects.csv',rows)
    fig = plt.figure(figsize=(13.7,6.55))
    fig.text(.035,.918,'全景新类检测的逐步变化',fontsize=20,weight='bold')
    fig.text(.035,.854,'每行相对上一步，单位为百分点。横线为按场景配对重采样的 95% 区间，空心点表示区间跨零。',
             color=SUB,fontsize=11.6)
    levels = np.array([5.25,4.25,3.25,2.25,1.25,-.16])
    for col,(metric,heading,limits,ticks) in enumerate(METRICS):
        x = .204+col*.263
        ax = fig.add_axes([x,.217,.194,.515])
        data = [r for r in rows if r['metric']==metric]
        ax.set_xlim(*limits)
        ax.set_ylim(-.78,5.85)
        ax.set_xticks(ticks)
        ax.set_yticks([])
        ax.tick_params(length=0,pad=4,labelsize=10)
        ax.set_title(heading,loc='left',pad=14,fontsize=12.5,weight='bold')
        ax.text(1.24,1.055,'差值',ha='right',color=SUB,fontsize=10,transform=ax.transAxes)
        ax.grid(True,axis='x',color=GRID,linewidth=.8)
        ax.axvline(0,color=SUB,linewidth=.9,zorder=1)
        ax.axhline(.53,color=GRID,xmin=0,xmax=1.26,clip_on=False)
        for i,(row,y) in enumerate(zip(data,levels)):
            last = i==len(data)-1
            lo,hi,delta = (row[k] for k in ('low','high','delta'))
            zero = lo<=0<=hi
            color = BLUE if last else SUB if zero else POS if delta>0 else NEG
            ax.hlines(y,lo,hi,color=color,linewidth=2.6 if last else 1.8,zorder=3)
            ax.vlines([lo,hi],y-.075,y+.075,color=color,linewidth=1.3,zorder=3)
            ax.scatter(delta,y,s=66 if last else 41,facecolor='white' if zero else color,
                       edgecolor=color,linewidth=1.5,zorder=4)
            if col==0:
                ax.text(-.055,y,row['stage'],ha='right',va='center',transform=ax.get_yaxis_transform(),
                        color=BLUE if last else INK,weight='bold' if last else 'normal')
            ax.text(1.24,y,f'{delta:+.3f}',ha='right',va='center',transform=ax.get_yaxis_transform(),
                    color=color,fontsize=10.8,weight='bold' if last else 'normal')
        fig.text(x,.121,f"{data[0]['before']:.3f}  →  {data[-1]['after']:.3f}",color=BLUE,
                 weight='bold',fontsize=12.5)
    fig.text(.035,.121,'原版与最终结果',fontsize=11.3,weight='bold')
    fig.text(.035,.044,'ERP v2 验证集共 1,228 张图、873 个场景。固定训练种子 3407。末两步为学生视图的 CPU 重放，推理时未使用外部教师。',
             color=SUB,fontsize=10.3)
    save(fig,root,'student_effects')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    draw(**vars(cli.parse_args()))
