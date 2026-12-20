"""Publication figures from frozen FSP_One results. Does not run or alter the simulator."""
from pathlib import Path
import sys, json, hashlib, os, logging, csv, zipfile
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib import transforms
from matplotlib.ticker import FuncFormatter
logging.getLogger("fontTools.subset").setLevel(logging.ERROR)
D=Path(__file__).resolve().parent
S=D.parent
OUT=D
primary="FSP_One"
abl="Abl_NoFSP"
main=[primary,'B5_MixBR','B2_AgeGreedy','B6_FSP_Q','B7_OS_MCCFR','Cert_FSP']
control='B0_NoInspect'
metrics=['loss','fpr','recall']
labels=['平均运营损失','误报率','发现率']
names=dict(zip(main,['FSP_One','B5  混合响应','B2  年龄贪心','B6  FSP-Q','B7  OS-MCCFR','原版 Cert-FSP']))
scale=np.array([1.,100.,100.])
def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
def check_inputs():
    # A portable copy of the exact CSV inputs can be used when outside the project.
    if (S/'summary'/'checks.json').exists() and (S/"data"/"common.csv").exists():
        base=S
    else:
        base=D/'inputs'
    summary=base/'summary'
    checks=json.loads((summary/'checks.json').read_text(encoding="utf8"))
    assert checks['passed'] and checks['primary']==primary and checks['seed_count']==20
    raw_hash=json.loads((base/'data'/'ok.json').read_text(encoding="utf8"))['common.csv']
    assert digest(base/'data'/'common.csv')==raw_hash
    needed=['intervals','per_seed','overview','paired']
    for k in needed:
        f=summary/(k+'.csv')
        assert digest(f)==checks['tables'][f.name],f
    obs=pd.read_csv(base/'data'/'common.csv')
    assert len(obs)==2660 and obs.N.eq(30000).all()
    assert not obs.duplicated(['seed','method','scenario']).any()
    ix=['method','seed']
    active=obs[obs.scenario<6]
    normal=obs[obs.scenario==6]
    assert active.attacked.eq(active.N).all() and normal.attacked.eq(0).all()
    assert active.groupby(ix).size().eq(6).all()
    sums=active.groupby(ix)[['hit','attacked']].sum()
    score=pd.DataFrame(dict(loss=active.groupby(ix).loss.mean(),
        fpr=(normal.alarm/normal.N).set_axis(pd.MultiIndex.from_frame(normal[ix])),
        recall=sums.hit/sums.attacked)).sort_index()
    seeds=pd.read_csv(summary/'per_seed.csv').set_index(ix).sort_index()
    pd.testing.assert_index_equal(score.index,seeds.index)
    assert set(seeds.index.get_level_values(1))==set(range(7150,7170))
    assert np.isfinite(score.values).all() and len(score)==380
    np.testing.assert_allclose(score.values,seeds[metrics].values,atol=1e-12,rtol=0)
    data=seeds[metrics]*scale
    stats=pd.read_csv(summary/'intervals.csv').set_index(['method','metric'])
    overall=pd.read_csv(summary/'overview.csv').set_index('method')
    ranks=data.groupby(level=0).mean()
    np.testing.assert_allclose(ranks,(overall.loc[ranks.index,metrics]*scale),atol=1.e-11,rtol=0)
    assert ranks.recall.idxmax()==primary
    assert overall.loc[primary,['loss_rank','fpr_rank','recall_rank']].tolist()==[6,4,1]
    draws=np.random.default_rng(507317).integers(0,20,(20000,20))
    intervals={}
    evidence=[]
    for m in main+[abl,control]:
        vals=data.loc[m].to_numpy()
        avg=vals.mean(axis=0)
        low,high=np.quantile(vals[draws].mean(axis=1),[.025,.975],axis=0)
        intervals[m]=np.array([avg,low,high])
        for j,k in enumerate(metrics):
            np.testing.assert_allclose(intervals[m][:,j],stats.loc[(m,k),['mean','lo','hi']].values*scale[j],rtol=0,atol=1.e-9)
            evidence.append(dict(method=m,metric=k,unit='task_s' if j==0 else 'percent',
                                 mean=avg[j],lo=low[j],hi=high[j],rank_out_of_19=int(overall.loc[m,k+'_rank'])))
    pd.DataFrame(evidence).to_csv(D/'plot_data.csv',index=False,float_format='%.13g',encoding='utf-8-sig')
    delta=data.loc[primary]-data.loc[abl]
    delta.index.name="seed"
    delta.to_csv(D/'paired_seeds.csv',float_format='%.13g',encoding='utf-8-sig')
    pair=pd.read_csv(summary/'paired.csv')
    assert len(pair)==54 and pair.target.eq(primary).all()
    ps=[]
    for r in pair.itertuples():
        a=(data.loc[primary,r.metric]-data.loc[r.against,r.metric]).to_numpy()
        w=(a>1.e-10).sum();l=(a< -1.e-10).sum()
        ps.append(binomtest(w,w+l).pvalue if w+l else 1.)
    ii=np.argsort(ps)
    corrected=np.minimum(1,np.maximum.accumulate(np.array(ps)[ii]*np.arange(len(pair),0,-1)))
    np.testing.assert_allclose(corrected,pair.holm.to_numpy()[ii],rtol=0,atol=1.e-12)
    sub=pair[pair.against==abl].set_index('metric').loc[metrics]
    mean=delta.mean(axis=0).to_numpy()
    low,high=np.quantile(delta.to_numpy()[draws].mean(axis=1),[.025,.975],axis=0)
    np.testing.assert_allclose(np.array([mean,low,high]),sub[['diff','lo','hi']].to_numpy().T*scale,atol=1.e-10,rtol=0)
    better=delta.to_numpy()*np.array([-1,-1,1])
    assert np.array_equal((better>1.e-10).sum(axis=0),sub.wins)
    assert np.array_equal((better< -1.e-10).sum(axis=0),sub.losses)
    assert np.array_equal((abs(better)<=1.e-10).sum(axis=0),sub.ties)
    sub=sub.copy()
    sub[['diff','lo','hi']]=np.array([mean,low,high]).T
    sub['unit']=['task_s','percentage_points','percentage_points']
    sub.to_csv(D/'ablation_values.csv',float_format='%.13g',encoding='utf-8-sig')
    print('Verified 2660 source records, 380 seed/strategy pairs, 54 Holm tests, displayed estimates and intervals.')
    return base,data,intervals,delta,sub
# Vector output embeds glyphs. All axes are on the original linear scale.
for f in ['msyh.ttc','msyhbd.ttc']:
    path=Path('C:/Windows/Fonts')/f
    if path.exists():fm.fontManager.addfont(path)
fonts={f.name for f in fm.fontManager.ttflist}
cn=next((x for x in ['Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','PingFang SC'] if x in fonts),None)
assert cn,'Please install a Simplified Chinese font'
mpl.rcParams.update({'font.family':cn,'font.size':11,'text.color':'#142c42','axes.unicode_minus':False,
    'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'path',
    'xtick.color':'#4d6373','ytick.color':'#4d6373','axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.bottom':False,'axes.spines.left':False,'axes.labelcolor':'#233d52','axes.axisbelow':True,
    'savefig.facecolor':'white','svg.hashsalt':'single-fsp-20261219','pdf.compression':8})
navy='#142d42';blue='#426d90';soft='#8ba6b8';teal='#007569';tint='#e5f5f1';orange='#b4551a'
grid='#dce6eb';muted='#4b6477';grey='#718899'
def txt(fig,x,y,s,size=11,c=navy,bold=False,ha='left',**kw):
    return fig.text(x,y,s,fontsize=size,color=c,ha=ha,va='center',fontweight='bold' if bold else 'normal',**kw)
def rule(fig,x1,y1,x2,y2,c=grid,lw=.85,**kw):
    fig.add_artist(Line2D([x1,x2],[y1,y2],lw=lw,color=c,transform=fig.transFigure,**kw))
def header(fig,title,subtitle):
    txt(fig,.038,.931,title,21,navy,True)
    txt(fig,.039,.862,subtitle,11.4,muted)
    rule(fig,.038,.815,.966,.815)
def save(fig,n):
    # Preview and 360 dpi print raster are derived from exactly the same axes as the vector exports.
    fig.canvas.draw()
    box=fig.bbox
    for item in fig.findobj(mpl.text.Text):
        if not item.get_visible() or not item.get_text():continue
        r=item.get_window_extent(renderer=fig.canvas.get_renderer())
        if r.width>0:assert r.x0>=-1 and r.x1<=box.x1+1 and r.y0>=-1 and r.y1<=box.y1+1,(item.get_text(),r)
    for suffix,res in [('png',360),('svg',None),('pdf',None),('_preview.png',116)]:
        file=D/(n+('.' if suffix[0]!='_' else '')+suffix)
        opts={} if res else {'metadata':({'CreationDate':None,'ModDate':None} if suffix=='pdf' else {'Date':None})}
        fig.savefig(file,dpi=res or 300,**opts)
    plt.close(fig)
def compare(data,I):
    f=plt.figure(figsize=(14.6,7.7),dpi=110)
    header(f,'FSP_One 与五种基线方法的对比','四期仿真   /   20 个独立种子   /   每种方法 360 万个有攻击回合、60 万个无攻击回合')
    txt(f,.038,.758,'(a)   平均运营损失',14,navy,True)
    txt(f,.466,.758,'任务·秒，越低越好',10.4,muted,ha='right')
    txt(f,.53,.758,'(b)   误报率与发现率',14,navy,True)
    txt(f,.965,.758,'越靠左上方越好',10.4,muted,ha='right')
    rule(f,.497,.16,.497,.78)
    bottom=.218;ht=.48;Y=lambda i:bottom+ht*(5.5-i)/6
    f.add_artist(Rectangle((.032,Y(0)-.037),.439,.074,transform=f.transFigure,facecolor=tint,edgecolor='none',zorder=-5))
    a=f.add_axes([.171,bottom,.201,ht],facecolor='none')
    a.set_xlim(17.95,23.05);a.set_xticks(range(18,24));a.tick_params(pad=8,labelsize=10)
    a.set_yticks([]);a.set_ylim(5.5,-.5);a.grid(axis='x',lw=.8,color=grid)
    for i,m in enumerate(main):
        x,lo,hi=I[m][:,0];col=teal if not i else blue
        y=Y(i)
        txt(f,.041,y,names[m],11.6 if not i else 11.1,teal if not i else navy,i==0)
        txt(f,.463,y,f'{x:.3f}',12.8,teal if not i else navy,i==0,'right')
        if i>0:rule(f,.038,y-.04,.467,y-.04,'#e5ecef',.7,zorder=-4)
        a.plot([lo,hi],[i,i],color=col,lw=2.25,solid_capstyle='round',zorder=4)
        a.scatter(x,i,s=78 if not i else 52,marker='D' if not i else 'o',color=col,zorder=5)
    a.set_xlabel('平均运营损失（任务·秒）',labelpad=8,fontsize=11)
    b=f.add_axes([.586,bottom,.373,ht])
    b.set_xlim(.72,4.8);b.set_ylim(48,92);b.grid(lw=.8,color=grid)
    b.set_xticks([1,2,3,4]);b.set_yticks([50,60,70,80,90])
    b.tick_params(pad=7,labelsize=10)
    b.set_xlabel('误报率（%）',labelpad=8,fontsize=11)
    b.set_ylabel('发现率（%）',labelpad=8,fontsize=11)
    for loc in ('left','bottom'):
        b.spines[loc].set_visible(True);b.spines[loc].set_color('#afc3ce')
    offsets=[(11,-2,'left'),(-3,-25,'center'),(-12,4,'right'),(15,-2,'left'),(-14,3,'right'),(12,1,'left')]
    for i,m in enumerate(main):
        (x,y),(lx,ly),(hx,hy)=I[m][:,1:];col=teal if not i else blue
        b.errorbar(x,y,xerr=[[x-lx],[hx-x]],yerr=[[y-ly],[hy-y]],fmt='none',ecolor=col,lw=1.65,capsize=2.0,zorder=4)
        b.scatter(x,y,s=90 if not i else 54,marker='D' if not i else 'o',color=col,zorder=5)
        ox,oy,align=offsets[i]
        for top,line in [(True,names[m]),(False,f'{x+1e-11:.3f}%  /  {y+1e-11:.3f}%')]:
            b.annotate(line,xy=(x,y),xytext=(ox,oy+(6.7 if top else -6.7)),textcoords='offset points',ha=align,va='center',
                fontsize=10.9 if top else 9.9,fontweight='bold' if top else 'normal',
                color=teal if not i else (navy if top else muted),
                bbox=dict(boxstyle='square,pad=0.08',facecolor='white',edgecolor='none',alpha=.93))
    rule(f,.038,.114,.966,.114)
    txt(f,.039,.078,'点表示 20 个种子的均值，误差线为 95% 置信区间，部分区间小于标记。右图数值依次为误报率、发现率。',10.1,muted)
    v=I[control][0]
    txt(f,.039,.036,f'不核验基线 B0 的运营损失为 {v[0]:.3f} 任务·秒，误报率和发现率均为 0%，未绘入坐标区。',10.1,muted)
    save(f,'01_comparison')
def ablate(data,I,delta,sub):
    f=plt.figure(figsize=(14.6,8.0),dpi=110)
    header(f,'FSP 学习先验的消融实验','移除先验时用均匀分布替代学习频率，保留相同的代价校准。配对差值 = FSP_One − 移除先验。')
    ranges=[(-.0063,.0005),(-.01,.126),(-.00515,.00515)]
    y_ticks=[[-.006,-.004,-.002,0],[0,.04,.08,.12],[-.004,-.002,0,.002,.004]]
    def signed(v,places):
        return f'{v:+.{places}f}'.replace('-','−')
    for j,k in enumerate(metrics):
        c=[teal,orange,blue][j];left=.038+j*.317;right=left+.292
        m=sub.loc[k];unit='任务·秒' if j==0 else '百分点'
        if j:rule(f,left-.012,.161,left-.012,.78)
        txt(f,left,.758,f'({chr(97+j)})   '+labels[j],13.7,navy,True)
        txt(f,right,.758,'越高越好' if j==2 else '越低越好',10.6,muted,ha='right')
        for row,(method,lab) in enumerate([(primary,'FSP_One'),(abl,'移除先验')]):
            y=.69-.045*row
            val=I[method][0,j]
            txt(f,left,y,lab,11.3,navy,row==0)
            txt(f,right,y,f'{val:.5f}'+(' 任务·秒' if not j else '%'),11.6,navy,row==0,'right')
        txt(f,left,.58,'平均配对差',11.2,c,True)
        txt(f,right,.58,signed(m['diff'],[6,5,6][j])+' '+unit,13.3,c,True,'right')
        x=np.arange(1,21)
        vals=delta[k].to_numpy().copy()
        vals[abs(vals)<1.e-11]=0
        b=f.add_axes([left+.047,.273,right-left-.051,.245])
        b.set_ylim(*ranges[j]);b.set_xlim(.25,20.75)
        b.set_yticks(y_ticks[j]);b.set_xticks([1,5,10,15,20])
        b.yaxis.set_major_formatter(FuncFormatter(lambda t,pos:'0' if not t else f'{t:.{2 if j==1 else 3}f}'.replace('-','−')))
        b.grid(axis='y',lw=.75,color=grid)
        b.tick_params(axis='both',pad=5,labelsize=9.5)
        b.axhspan(m.lo,m.hi,color=c,alpha=.135,lw=0,zorder=.4)
        b.axhline(0,lw=1.05,c=grey,zorder=1)
        b.axhline(m['diff'],lw=1.4,c=c,ls=(0,(4,2.4)),zorder=3)
        b.vlines(x,0,vals,color=c,lw=1.65,alpha=.57,zorder=2)
        b.scatter(x,vals,s=32,lw=.7,edgecolors='white',facecolors=c,zorder=5)
        txt(f,(left+right)/2,.194,'95% CI  ['+signed(m.lo,[6,5,6][j])+', '+signed(m.hi,[6,5,6][j])+']',10.6,navy,False,'center')
        p='p < 0.001' if m.holm<.001 else f'p = {m.holm:.3f}'
        txt(f,(left+right)/2,.145,['损失降低','误报率升高','发现率差异不显著'][j]+'   ·   '+p,11.2,c,True,'center')
    rule(f,.038,.10,.966,.10)
    txt(f,.039,.064,'横轴为配对种子序号 1–20。圆点为各种子差值，虚线为均值，阴影为按种子重采样得到的单项 95% 置信区间。',10.1,muted)
    txt(f,.039,.026,'纵轴单位与各列平均配对差一致。p 值来自双侧符号检验，沿用全部 54 项比较的 Holm 校正。',10.1,muted)
    save(f,'02_ablation')
if __name__=='__main__':
    home,data,I,delta,sub=check_inputs()
    compare(data,I)
    ablate(data,I,delta,sub)
