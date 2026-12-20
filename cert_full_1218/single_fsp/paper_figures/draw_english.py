"""Generate only the two English-labelled result figures from verified E3 records."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from matplotlib.legend_handler import HandlerErrorbar
from draw import main, primary, abl, metrics, D, scale, digest
import json, hashlib
dst=D/'english'
dst.mkdir(exist_ok=True)
base=D.parent
if not (base/'summary'/'per_seed.csv').exists():base=D/'inputs'
meta=json.loads((base/'summary'/'checks.json').read_text())
assert meta['passed'] and meta['primary']==primary and meta['seed_count']==20
for file in ['per_seed.csv','intervals.csv','paired.csv']:
    assert digest(base/'summary'/file)==meta['tables'][file]
byseed=pd.read_csv(base/'summary'/'per_seed.csv').set_index(['method','seed'])[metrics].sort_index()*scale
means=pd.read_csv(base/'summary'/'intervals.csv').set_index(['method','metric'])
paired=pd.read_csv(base/'summary'/'paired.csv')
paired=paired[paired.against.eq(abl)].set_index('metric').loc[metrics,['diff','lo','hi']].to_numpy()*scale[:,None]
delta=byseed.loc[primary]-byseed.loc[abl]
draws=np.random.default_rng(507317).integers(0,20,(20000,20))
def estimates(series):
    a=series.to_numpy()
    assert a.shape==(20,3)
    return np.column_stack([a.mean(axis=0),np.quantile(a[draws].mean(axis=1),[.025,.975],axis=0).T])
np.testing.assert_allclose(estimates(delta),paired,atol=1.e-10,rtol=0.)
M=[]
for m in main:
    v=estimates(byseed.loc[m])
    np.testing.assert_allclose(v,means.loc[m].loc[metrics,['mean','lo','hi']].values*scale[:,None],atol=1e-10,rtol=0)
    M.append(v)
M=np.array(M)
assert M.shape==(6,3,3)
mpl.rcParams.update({'font.family':['Arial','DejaVu Sans'],'font.size':12,'axes.labelsize':14,'xtick.labelsize':11.5,
    'ytick.labelsize':11.5,'axes.edgecolor':'#7891a5','axes.linewidth':.85,'text.color':'#172f43',
    'axes.labelcolor':'#172f43','xtick.color':'#294459','ytick.color':'#294459','xtick.major.size':3.5,
    'ytick.major.size':3.5,'axes.axisbelow':True,'axes.spines.top':False,'axes.spines.right':False,
    'axes.unicode_minus':True,'svg.fonttype':'path','pdf.fonttype':42,'savefig.facecolor':'white',
    'svg.hashsalt':'fsp-en-science'})
names=['FSP_One','Mix-BR','Age-Greedy','FSP-Q','OS-MCCFR','Cert-FSP']
colors=['#00786c','#bc531d','#3671b5','#8862a5','#b18320','#53677d']
markers=['D','s','o','^','P','v']
grid='#dce5eb'
def save(f,name):
    f.canvas.draw()
    for t in f.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text():continue
        assert not any('\u4e00'<=letter<='\u9fff' for letter in t.get_text())
        b=t.get_window_extent(f.canvas.get_renderer())
        if b.width>0 and b.height>0:assert f.bbox.contains(b.x0,b.y0) and f.bbox.contains(b.x1,b.y1),t.get_text()
    for ext in ['pdf','svg','png']:
        meta={'CreationDate':None,'ModDate':None} if ext=='pdf' else {'Date':None} if ext=='svg' else {}
        f.savefig(dst/(name+'.'+ext),metadata=meta,dpi=360)
    f.savefig(dst/(name+'_preview.png'),dpi=128)
    plt.close(f)
def comparison():
    f,(a,b)=plt.subplots(1,2,figsize=(13.6,5.65),dpi=110)
    f.subplots_adjust(left=.103,right=.979,top=.823,bottom=.152,wspace=.245)
    a.set_xlim(17.98,23.02);a.set_xticks(range(18,24))
    a.set_ylim(5.55,-.55);a.set_yticks(np.arange(6),names)
    a.set_xlabel('Mean operational loss (task·s)',labelpad=10)
    a.tick_params(axis='y',length=0,pad=9)
    a.set_ylabel('Method',labelpad=9)
    a.grid(axis='x',color=grid,lw=.82)
    a.spines['left'].set_visible(False)
    a.axhspan(-.465,.465,lw=0,facecolor='#e9f5f2',zorder=-4)
    a.get_yticklabels()[0].set_color(colors[0]);a.get_yticklabels()[0].set_fontweight('bold')
    for i in range(5):a.axhline(i+.5,lw=.65,color='#e5ebef',zorder=-3)
    b.set_xlabel('False positive rate (%)',labelpad=10)
    b.set_ylabel('Detection rate (%)',labelpad=8)
    b.set_xlim(.75,4.60);b.set_ylim(51.8,90.0)
    b.set_xticks(np.arange(1,4.6,.5));b.set_yticks(np.arange(55,91,5))
    b.grid(lw=.82,color=grid)
    legend=[]
    for j,m in enumerate(main):
        c=colors[j];shape=markers[j]
        x,l,h=M[j,0]
        _,_,g=a.errorbar(x,j,xerr=[[x-l],[h-x]],fmt='none',color=c,elinewidth=2.2,capsize=4.7,capthick=1.75,zorder=3)
        a.plot(x,j,marker=shape,markersize=10.0 if j==0 else 9.1,color=c,lw=0,zorder=4)
        x,l,h=M[j,1];y,b0,b1=M[j,2]
        b.errorbar(x,y,xerr=[[x-l],[h-x]],yerr=[[y-b0],[b1-y]],fmt='none',
                   color=c,elinewidth=1.9,capsize=4.0,capthick=1.5,zorder=3)
        b.plot(x,y,marker=shape,color=c,ms=10.4 if not j else 9.5,lw=0,zorder=4)
        legend.append(Line2D([],[],marker=shape,markersize=9,color=c,lw=0,label=names[j]))
    leg=a.errorbar([],[],xerr=[1],fmt='none',ecolor='#405e70',elinewidth=1.7,capsize=4.5,capthick=1.5,label='95% CI')
    f.legend(handles=legend+[leg],loc='upper center',bbox_to_anchor=(.5,.982),ncol=7,frameon=False,
         columnspacing=1.6,handletextpad=.48,handlelength=1.5,fontsize=12.3,handler_map={type(leg):HandlerErrorbar(xerr_size=.8)})
    save(f,'01_comparison')
def ablation():
    f,axes=plt.subplots(1,3,figsize=(14.2,5.4),dpi=110)
    f.subplots_adjust(left=.078,right=.986,bottom=.158,top=.819,wspace=.345)
    fills='#d9e9f4';col='#256299';dot='#00786c'
    ranges=[(-.0062,.00035),(-.008,.124),(-.0051,.0051)]
    ticks=[np.arange(-6,1,1)/1000,np.arange(0,13,2)/100.,np.arange(-4,5,2)/1000]
    units=['Δ Operational loss (task·s)','Δ False positive rate (pp)','Δ Detection rate (pp)']
    for j,ax in enumerate(axes):
        x=np.arange(1,21)
        v=delta.iloc[:,j].to_numpy().copy()
        v[np.abs(v)<1e-10]=0.
        mu,lo,hi=paired[j]
        ax.set_xlim(.15,20.85);ax.set_ylim(*ranges[j])
        ax.set_xticks([1,5,10,15,20]);ax.set_yticks(ticks[j])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p,dec=[3,2,3][j]:'0' if abs(v)<1e-10 else f'{v:.{dec}f}'.replace('-','−')))
        ax.set_xlabel('Seed index',labelpad=9)
        ax.set_ylabel(units[j],labelpad=7)
        ax.grid(axis='y',color=grid,lw=.8)
        ax.axhspan(lo,hi,color=fills,lw=0,zorder=.25)
        ax.axhline(0,color='#556d80',lw=1.05,zorder=2)
        ax.vlines(x,0,v,color='#59a79e',lw=1.65,zorder=2.1)
        ax.axhline(mu,color=col,lw=2.,ls=(0,(4.2,2.6)),zorder=2.2)
        ax.scatter(x,v,color=dot,s=42,edgecolor='white',linewidth=.85,zorder=3)
    f.legend(handles=[Line2D([],[],color=dot,marker='o',markersize=8,lw=0,label='FSP_One − Abl_NoFSP'),
        Line2D([],[],color=col,lw=2,ls=(0,(4.2,2.6)),label='Mean paired difference'),
        Patch(facecolor=fills,edgecolor='none',label='95% CI')],loc='upper center',bbox_to_anchor=(.50,.986),
        frameon=False,ncol=3,fontsize=12.8,columnspacing=2.4,handlelength=2.25,handletextpad=.65)
    save(f,'02_ablation')
if __name__=='__main__':
    comparison();ablation()
    print('Verified 6 methods, 20 paired seeds, 3 metrics and their 95% intervals.')
