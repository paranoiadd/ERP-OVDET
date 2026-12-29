"""Static figures for the experiment report, generated only from audited records."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fonts
from matplotlib.ticker import MaxNLocator
import numpy as np

INK='#192b42'
SUB='#47596e'
GRID='#d7dfe7'
POS='#007465'
NEG='#ac3a31'
BLUE='#1d5397'
COLORS=(SUB,BLUE,POS,'#944e9f','#b45e16')


def setup():
    installed={f.name for f in fonts.fontManager.ttflist}
    selected=next((name for name in ('Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC')
                   if name in installed),None)
    if selected is None:
        raise RuntimeError('please install a Chinese Matplotlib font')
    plt.rcParams.update({'font.family':selected,'font.size':11,'axes.unicode_minus':False,
                         'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,
                         'axes.spines.bottom':False,'axes.labelcolor':SUB,'text.color':INK,
                         'xtick.color':SUB,'ytick.color':INK,'svg.hashsalt':'erp-v2',
                         'figure.facecolor':'white','axes.facecolor':'white'})


def save(fig,base,name):
    for ext in ('png','svg'):
        fig.savefig(base/(name+'.'+ext),dpi=146 if ext=='png' else None,
                    metadata={'Date':None} if ext=='svg' else None)
    plt.close(fig)


def read_csv(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def repeat(base):
    state=json.loads((base/'experiments.json').read_bytes())
    if set(state['completed'].values())!={3} or state['draws']!=2000:
        raise ValueError('need three complete paired seeds')
    effects=state['effects']
    order=[('dense_focus','加密 + 引导裁剪'),('dense_recover','加密 + 恢复图片'),
           ('dense','仅加密伪框'),('recover','仅恢复图片'),('focus','仅引导裁剪')]
    metrics=[('Novel_AP_s','小目标 AP'),('Novel_AP50_s','小目标 AP50'),('Novel_AP50','整体 Novel AP50')]
    fig=plt.figure(figsize=(13,6.1))
    fig.text(.035,.920,'训练改动对新类检测的影响',fontsize=21,weight='bold')
    fig.text(.035,.855,'相同的 90,000 步起点，分别微调 4,000 步。相对原生微调对照的平均变化，单位为百分点。',color=SUB,fontsize=12)
    widths=[.24,.24,.24]
    for col,((metric,title),width) in enumerate(zip(metrics,widths)):
        left=.178+.273*col
        ax=fig.add_axes([left,.225,width,.50])
        estimates=[effects[arm+'_vs_control'] for arm,_ in order]
        if any(e['matched_seeds']!=[3407,3408,3409] for e in estimates):
            raise ValueError('inconsistent seeds')
        values=np.asarray([[v['effect'][metric]['mean'],*v['scene_intervals'][metric]] for v in estimates])
        lo,hi=min(0.,float(values.min())),max(0.,float(values.max()))
        step=.25 if hi-lo<1.8 else .5
        xmin=np.floor(lo/step)*step
        xmax=np.ceil(hi/step)*step
        ax.set_xlim(xmin-.03*(xmax-xmin),xmax+.06*(xmax-xmin))
        ax.set_ylim(4.55,-.65)
        ax.set_xticks(np.arange(xmin,xmax+.001,step*2 if (xmax-xmin)/step>5.5 else step))
        ax.set_yticks(range(5),[name for _,name in order] if not col else ['']*5)
        ax.tick_params(length=0,pad=8,labelsize=10.6)
        ax.grid(axis='x',linewidth=.8,color=GRID,zorder=0)
        ax.axvline(0,color=SUB,linewidth=1.1,zorder=1)
        ax.set_title(title,fontsize=13.5,pad=13,weight='bold',loc='left')
        for y,(d,lb,ub) in enumerate(values):
            color=POS if lb>0 else (NEG if ub<0 else BLUE)
            ax.hlines(y,lb,ub,lw=2.3,color=color,zorder=2)
            ax.scatter([d],[y],s=48,color=color,zorder=3,marker='o' if lb<=0<=ub else 'D')
            ax.annotate(f'{d:+.2f}',(d,y),xytext=(0,7),textcoords='offset points',
                        ha='center',va='bottom',fontsize=10.6,color=color)
    fig.text(.035,.089,'横线为按来源分层、以场景为单位配对重采样 2,000 次所得的 95% 区间。菱形表示区间不跨 0。',fontsize=10.8,color=SUB)
    fig.text(.035,.041,'每次使用相同场景比较 3407、3408、3409 三个微调种子，再取均值。所有实验共享同一验证集。',fontsize=10.8,color=SUB)
    save(fig,base,'repeat_effects')


def curves(base):
    records=read_csv(base/'curve.csv')
    names=[('world_full','原基线','o'),('f_dense_focus','加密 + 引导裁剪','^'),('f_dense','仅加密伪框','s'),
           ('f_micro_focus','追加窄窗 + 引导裁剪','D'),('f_focus','仅引导裁剪','v')]
    if {r['job'] for r in records} - {t[0] for t in names}:
        raise ValueError('please label all available training conditions')
    active=[row for row in names if any(r['job']==row[0] for r in records)]
    if len(active)<2:
        raise ValueError('need at least one complete new 90k trajectory')
    fig=plt.figure(figsize=(14.6,6.5))
    fig.text(.037,.913,'从 SoCo 初始化开始的 90,000 步训练',fontsize=20,weight='bold')
    steps=np.arange(1,10)
    for j,(field,title) in enumerate([('Novel_log_AP_s','新类小目标 AP (%)'),
                                     ('Novel_log_AP_50','整体 Novel AP50 (%)'),
                                     ('Base_log_AP_50','整体 Base AP50 (%)')]):
        ax=fig.add_axes([.065+j*.318,.23,.268,.50])
        ax.set_title(title,loc='left',fontsize=13,pad=12,weight='bold')
        ax.grid(axis='y',color=GRID,lw=.8,zorder=0)
        for n,(key,label,marker) in enumerate(active):
            data=[r for r in records if r['job']==key]
            if [int(r['step']) for r in data]!=(steps*10000).tolist():
                raise ValueError('incomplete schedule')
            values=[float(r[field]) for r in data]
            color=COLORS[next(i for i,item in enumerate(names) if item[0]==key)]
            ax.plot(steps,values,color=color,marker=marker,lw=1.8,markersize=5,
                    linestyle='--' if not n else '-',label=label)
        ax.set_xticks(steps)
        ax.set_xlim(.75,9.25)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.tick_params(length=0,pad=6,labelsize=10.5)
        ax.set_xlabel('迭代次数（万步）',labelpad=6)
        if not j:
            ax.set_ylim(bottom=0)
            handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,ncol=len(active),frameon=False,loc='center left',
               bbox_to_anchor=(.027,.838),fontsize=11.2,handlelength=2.5,columnspacing=1.45)
    fig.text(.037,.050,'每万步在同一批 1,228 张验证图上原生推理一次。曲线统一使用日志精度，最终比较固定使用第 9 万步的逐框复算值。',fontsize=10.9,color=SUB)
    save(fig,base,'training_curves')


def vocabulary(base):
    """Paired difference in change. Use fixed comparisons, even when other variants are available."""
    comparisons = [
        ('f_dense','n90','仅加密教师伪框'),
        ('f_dense_focus','n90','加密伪框并引导裁剪'),
        ('g_s30','f_dense_focus','仅三倍整图'),
        ('f_dense_focus_scene','f_dense_focus','场景选倍率'),
        ('f_dense_focus_vote','f_dense_focus','三尺度投票')]
    items = {(r['job'],r['control']):r for r in read_csv(base/'vocabulary_changes.csv')
             if r['group']=='lt32' and r['metric']=='match50'}
    selected = [items[(n,c)] for n,c,_ in comparisons]
    if any(int(row['pairs'])!=447 or int(row['draws'])!=2000 for row in selected):
        raise ValueError('ERP v2 geometry matching or resampling changed')
    ypos = np.array([5.6, 4.62, 2.77, 1.79, .81])
    fig = plt.figure(figsize=(14.5,6.2))
    fig.text(.035,.912,'同一画面里，已知类和新类的命中率如何变化',fontsize=20,weight='bold')
    fig.text(.035,.845,'原生输入短边不足 32 像素，217 张验证图，共 447 对目标。点为增量，线为 95% 场景配对区间，单位为百分点。',fontsize=11.5,color=SUB)
    for j,(prefix,title) in enumerate([('base','已知类'),('novel','新类'),('gap','新类增量减去已知类增量')]):
        x0 = .249+j*.247
        ax = fig.add_axes([x0,.183,.183,.549])
        ax.set_xlim(-7.2,17.6)
        ax.set_ylim(.18,6.52)
        ax.set_title(title,loc='left',fontsize=12.5,pad=10,weight='bold')
        ax.set_yticks([])
        ax.set_xticks([-5,0,5,10,15],['−5','0','+5','+10','+15'])
        ax.tick_params(length=0,pad=6,labelsize=10.1)
        ax.grid(axis='x',lw=.7,color=GRID)
        ax.axvline(0,color=SUB,lw=1.2)
        for row,y,(_,_,label) in zip(selected,ypos,comparisons):
            v,lo,hi = [float(row[prefix+'_'+s]) for s in ('delta_pp','low','high')]
            if min(lo,v)<-7.2 or max(hi,v)>17.6:
                raise ValueError('change axis limits to include interval')
            color = (POS if lo>0 else NEG if hi<0 else SUB) if prefix!='gap' else (BLUE if lo>0 or hi<0 else SUB)
            ax.plot([lo,hi],[y,y],color=color,lw=2.3,solid_capstyle='round')
            ax.scatter([v],[y],s=61,c=[color],marker='D' if prefix=='gap' else 'o',linewidths=0,zorder=5)
            ax.text(1.035,y,f'{v:+.1f}'.replace('-','−'),ha='left',va='center',
                    transform=ax.get_yaxis_transform(),fontsize=11.7,weight='bold',color=color)
            if j==0:
                ax.text(-1.17,y,label,ha='left',va='center',transform=ax.get_yaxis_transform(),fontsize=12)
        if j==0:
            for y,label in [(6.36,'训练改动  ·  对照为原版 90k'),(3.56,'推理改动  ·  对照为原生输入')]:
                ax.text(-1.17,y,label,transform=ax.get_yaxis_transform(),color=BLUE,weight='bold',fontsize=11.4)
    fig.text(.035,.080,'前两项均为固定 90k 末步的原生推理。后三项共用加密伪框和引导裁剪权重。命中须同类且 IoU 至少为 0.50。',color=SUB,fontsize=10.9)
    fig.text(.035,.035,'误差线取自按来源分层的 2,000 次场景重采样。各组只有一个完整训练种子。',color=SUB,fontsize=10.9)
    save(fig,base,'matched_vocabulary')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('--curves',action='store_true')
    parser.add_argument('--vocabulary',action='store_true')
    opts=parser.parse_args()
    setup()
    repeat(opts.base)
    if opts.curves:
        curves(opts.base)
    if opts.vocabulary:
        vocabulary(opts.base)
