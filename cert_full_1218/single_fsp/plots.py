"""Scientific figures for one preselected policy. No figure data entered by hand."""
from pathlib import Path
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from analysis import primary, names,metrics
for fn in ['msyh.ttc','msyhbd.ttc']:
    p=Path('C:/Windows/Fonts')/fn
    if p.exists():font_manager.fontManager.addfont(p)
mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'pdf.fonttype':42,
    'font.size':10.5,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.top':False,'axes.edgecolor':'#c6d5df',
    'axes.labelcolor':'#375167','xtick.color':'#375167','ytick.color':'#375167','xtick.major.size':0,'ytick.major.size':0})
deep='#183649';base='#516b7e';fcolor='#007561';old='#b34c19';ctrl='#6054b0';quiet='#e1e8ed'
colors={primary:fcolor,'Cert_FSP':old,'Abl_NoFSP':ctrl}
labels=['B0  不核验','B1  随机','B2  年龄贪心','B3  信息价值','B4  标称响应','B5  混合响应','B6  FSP-Q','B7  OS-MCCFR',
        '原版 Cert-FSP','上一轮均衡版','低误切换版','低延误版','混合版','固定概率规则','去重版','投影版','纯规则对照','FSP_One','移除 FSP 先验']
label=dict(zip(names,labels))
dest=Path('figures')
def save(f,n):
    f.savefig(dest/(n+'.png'),dpi=145,facecolor='white')
    f.savefig(dest/(n+'.pdf'),metadata={'CreationDate':None,'ModDate':None},facecolor='white')
    plt.close(f)
def ranking(df):
    ci=pd.read_csv('summary/intervals.csv').set_index(['method','metric'])
    order=[primary,'Cert_FSP','FSP_Balance','Abl_NoFSP']+names[:8]+[names[i] for i in [10,11,12,14,15,13,16]]
    assert len(set(order))==len(order)==19
    fig,ax=plt.subplots(1,3,figsize=(14,9.5))
    fig.subplots_adjust(left=.186,right=.985,top=.825,bottom=.139,wspace=.085)
    fig.text(.04,.93,'同一策略的三项指标',color=deep,weight='bold',size=21)
    fig.text(.04,.883,'四期模型    /    20 个新训练种子    /    每种策略 360 万个共同场景回合和 60 万个无攻击回合',color=base,size=11)
    for i,(a,m,l) in enumerate(zip(ax,metrics,['平均运营损失（任务·秒） ↓','回合误报率（%） ↓','回合发现率（%） ↑'])):
        mult=1 if m=='loss' else 100
        v=df.loc[order,m]*mult
        top=ci.xs(m,level=1).hi.max()*mult
        lo=ci.xs(m,level=1).lo.min()*mult
        good=v.max() if i==2 else v.min()
        rng=top-lo
        a.set_xlim(lo-.065*rng,top+.33*rng)
        a.set_ylim(-.6,len(order)-.45);a.invert_yaxis()
        a.set_title(l,loc='left',pad=12,size=12,color=deep,weight='bold')
        a.set_yticks([])
        a.set_axisbelow(True)
        a.xaxis.set_major_locator(MaxNLocator(nbins=5))
        a.grid(axis='x',lw=.8,color=quiet)
        for y,s in enumerate(order):
            c=colors.get(s,base);value=v.loc[s];best=abs(value-good)<1.e-9
            if s in colors:a.axhspan(y-.47,y+.47,facecolor=c,alpha=.07,edgecolor='none',zorder=-3)
            if i==0:
                a.text(-.047,y,label[s],transform=a.get_yaxis_transform(),ha='right',va='center',color=c,size=10.6,
                       weight='bold' if s==primary else 'normal')
            if y in [4,12,17]:a.axhline(y-.5,lw=.9,color=quiet)
            lower,upper=ci.loc[(s,m),['lo','hi']].values*mult
            a.plot([lower,upper],[y,y],color=c,lw=2.5,alpha=.85,solid_capstyle='round')
            a.scatter([value],[y],s=46 if best or s==primary else 27,marker='D' if best else 'o',color=c,zorder=4)
            a.text(upper+.037*rng,y,f'{value:.4f}' if i==0 else f'{value:.3f}',va='center',color=c,
                   size=10.1,weight='bold' if best or s==primary else 'normal')
    fig.text(.04,.063,'菱形标记该列最优样本均值，线段为按种子重采样的单项 95% 区间。图中的排名不代表差异显著。',size=10,color=base)
    fig.text(.04,.03,'发现要求同链路、同核验窗口内存在有效证据且返回告警。误报按有告警的无攻击回合计数。',size=10,color=base)
    save(fig,'comparison')
def frontier(df):
    curve=pd.read_csv('evidence/envelope.csv')
    curve=curve[curve.fpr_bound<.10].reset_index(drop=True)
    fig,ax=plt.subplots(1,2,figsize=(13,6.2))
    fig.subplots_adjust(left=.078,right=.97,bottom=.244,top=.72,wspace=.23)
    fig.text(.045,.90,'误报率限制下的运营损失与发现率',size=19,color=deep,weight='bold')
    fig.text(.045,.835,'固定 20 组评估样本，允许每个种子使用各自的策略表。两幅图分别求解，不能把两条曲线拼成一个策略。',color=base,size=10.5)
    v=df.loc[primary]
    for i,(a,k,j,txt) in enumerate(zip(ax,['lowest_loss','highest_recall'],['loss','recall'],['最低平均运营损失（任务·秒）','最高发现率（%）'])):
        sy=100 if i else 1
        xs=curve.fpr_bound*100;ys=curve[k]*sy
        a.grid(color=quiet,linewidth=.75,zorder=-1)
        a.set_title(txt,loc='left',size=12,weight='bold',color=deep,pad=11)
        a.plot(xs,ys,color=base,lw=2.2)
        a.scatter(xs,ys,s=15,color=base)
        a.set_xlabel('允许的误报率上限（%）',labelpad=7)
        a.set_xlim(-.10,4.15)
        a.set_ylim(min(ys.min(),v[j]*sy)-(1.8 if i else .09),max(ys.max(),v[j]*sy)+(2.9 if i else .1))
        a.xaxis.set_major_locator(MaxNLocator(nbins=6))
        a.axvline(x=v.fpr*100,c=fcolor,ls='--',lw=.8)
        a.scatter([v.fpr*100],[v[j]*sy],s=83,color=fcolor,zorder=5)
        a.annotate(f'FSP_One   {v[j]*sy:.3f}',xy=(v.fpr*100,v[j]*sy),
                   xytext=(.39,.45 if i else .57),textcoords='axes fraction',color=fcolor,weight='bold',ha='left',
                   arrowprops={'color':fcolor,'arrowstyle':'-','linewidth':1.})
        a.annotate(f'{ys.iloc[0]:.3f}',xy=(0,ys.iloc[0]),xytext=(9,1),textcoords='offset points',color=base)
    fig.text(.045,.09,'灰线是样本上各个误报率上限对应的单项界限。绿色点是同一个 FSP_One 的独立复验均值。',size=10.2,color=base)
    fig.text(.045,.036,'界限只用于检查三个目标是否相容。求解时未向策略提供场景标签或模拟真值。',size=10.2,color=base)
    save(fig,'envelope')
def run():
    dest.mkdir(exist_ok=True)
    df=pd.read_csv('summary/overview.csv').set_index('method')
    ranking(df);frontier(df)
if __name__=='__main__':run()
