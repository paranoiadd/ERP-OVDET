"""Publication figure for the paired 4k student experiment, including a common false-alarm budget."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import numpy as np

try:
    from .audit import check, read, table
    from .plots import BLUE, GRID, INK, POS, SUB, plt, read_csv, save, setup
except ImportError:
    from audit import check, read, table
    from plots import BLUE, GRID, INK, POS, SUB, plt, read_csv, save, setup


LABELS = dict(whole='回到整图',student='整图并恢复图片',rb_context='外扩上下文',rb_tight='贴合伪框')
PHASES = ('identity','boxes')


def summary(base):
    results = read_csv(base/'scale_complement_series.csv')
    contrasts = read_csv(base/'scale_complement_effects.csv')
    rates = read_csv(base/'small_froc.csv')
    source = read(base/'scale_complement_effects.json')
    check(source['draws']==2000 and len(results)==60,'incomplete experiment')
    rows = []
    for key,name in LABELS.items():
        row = dict(arm=key,label=name)
        for mode in PHASES:
            matched = [r for r in results if r['arm']==key and r['case']==mode]
            check(sorted(int(r['seed']) for r in matched)==[3407,3408,3409],'unmatched 4k repetitions')
            for metric in ('Novel_AP_s','Novel_AP50_s','Novel_AP','small_hits','u8_hits'):
                row[mode+'_'+metric] = mean(float(r[metric]) for r in matched)
            for b,k in [(.1,'tp122'),(.5,'tp614')]:
                v, = [float(r['tp']) for r in rates if r['job']==key+'_'+mode and float(r['fp_per_image'])==b]
                row[mode+'_'+k] = v
        a, = [r for r in contrasts if r['arm']==key and r['contrast']=='boxes_minus_identity'
              and r['metric']=='Novel_AP_s']
        for k in ('delta','low','high'):
            row[k] = float(a[k])
        check(abs(row['boxes_Novel_AP_s']-row['identity_Novel_AP_s']-row['delta'])<1.e-7,'different effect')
        rows.append(row)
    return rows


def draw(base):
    setup()
    data = summary(base)
    fig = plt.figure(figsize=(12.1,5.65))
    fig.text(.035,.918,'单学生补充尺度后的新类小目标检测',fontsize=19,weight='bold')
    fig.text(.035,.853,'同一 90k 起点  /  各续训 4k  /  三个续训种子取均值  /  验证集 1,228 张图',color=SUB)
    fig.text(.045,.766,'续训方案',fontsize=12,weight='bold')
    fig.text(.205,.766,'小目标 AP（%）',fontsize=12,weight='bold')
    fig.text(.492,.766,'AP 差值与 95% 区间',fontsize=12,weight='bold')
    fig.text(.806,.766,'固定误报下的命中数',fontsize=12,weight='bold')
    fig.text(.046,.699,'验证集前向次数',fontsize=10,color=SUB)
    fig.text(.205,.699,'3,402 次',color=BLUE,fontsize=10)
    fig.text(.310,.699,'4,912 次',color=POS,fontsize=10,weight='bold')
    fig.text(.492,.699,'补充尺度减去原设置，单位为百分点',color=SUB,fontsize=10)
    fig.text(.806,.699,'全验证集至多 122 个误报',color=SUB,fontsize=10)
    ax = fig.add_axes([.49,.197,.21,.445])
    ax.set_xlim(-.40,.80)
    ax.set_ylim(3.55,-.55)
    ax.set_yticks([])
    ax.set_xticks(np.arange(-.4,.81,.2))
    ax.tick_params(axis='x',length=0,pad=4,labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color=GRID,linewidth=.75)
    ax.axvline(0,color=SUB,lw=1.1,zorder=1)
    for j,row in enumerate(data):
        y = .197+.445*(3.55-j)/4.1
        color = POS if row['low']>0 else INK
        ax.plot([row['low'],row['high']],[j,j],color=color,lw=1.8,solid_capstyle='round')
        ax.scatter([row['delta']],[j],color=color,s=56 if row['low']>0 else 36,zorder=3)
        def label(x,v,c=INK,strong=False):
            fig.text(x,y,v,va='center',fontsize=11,color=c,weight='bold' if strong else 'normal')
        label(.045,row['label'])
        label(.205,f"{row['identity_Novel_AP_s']:.3f}",BLUE)
        label(.275,'→',SUB)
        label(.310,f"{row['boxes_Novel_AP_s']:.3f}",POS,True)
        label(.713,f"{row['delta']:+.3f}",color,row['low']>0)
        label(.808,f"{row['identity_tp122']:.1f}",BLUE)
        label(.868,'→',SUB)
        label(.902,f"{row['boxes_tp122']:.1f}",POS,True)
    fig.text(.035,.071,'按来源分层，按场景配对重采样 2,000 次。区间只反映场景抽样波动。命中数按各组可接受的最低分数计算。',color=SUB,fontsize=10)
    table(base/'student_tradeoff.csv',data)
    save(fig,base,'student_tradeoff')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('base',type=Path)
    draw(**vars(cli.parse_args()))
