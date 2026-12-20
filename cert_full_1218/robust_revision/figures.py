"""Render English-only scientific plots directly from the checked numerical tables."""
from summarize import root,dest,primary,main,aux,panels,sha,close,np,pd,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
import pymupdf
out=root/'figures'
C='#007D75';blue='#476D96';warm='#CC6726';purple='#745A99'
ink='#1C344C';grid='#D8E2EC'
names=dict(zip(primary+aux,['No check','Random','Age greedy','VoI rule','Nominal BR','Mix BR','FSP-Q','OS-MCCFR','Cert-FSP','BR (0, 1, 5)','Last round']))
palette=dict(zip(primary+aux,['#9AAFC2','#9AAFC2',blue,blue,blue,warm,'#6073AC',purple,C,warm,'#748DA7']))
configs=[n for n,*_ in panels]
labels={n:f'T = {t}, L = {l}' for n,t,l,_ in panels}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'mathtext.fontset':'dejavusans',
    'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':ink,'xtick.color':ink,
    'ytick.color':ink,'text.color':ink,'axes.edgecolor':'#7C90A3','axes.axisbelow':True,
    'axes.labelsize':12,'axes.labelpad':7,'xtick.labelsize':10,'ytick.labelsize':10,'legend.frameon':False})
def export(fig,name,n):
    fig.canvas.draw()
    for ax in fig.axes:
        ticks=[l.get_window_extent() for l in ax.get_xticklabels() if l.get_visible()]
        assert all(a.x1<b.x0+2 for a,b in zip(ticks,ticks[1:])) or any(l.get_rotation() for l in ax.get_xticklabels())
        visible=[t for t in ax.get_xticklabels() if min(ax.get_xlim())<=t.get_position()[0]<=max(ax.get_xlim())]
        visible.extend(t for t in ax.get_yticklabels() if min(ax.get_ylim())<=t.get_position()[1]<=max(ax.get_ylim()))
        for t in [*visible,ax.xaxis.label,ax.yaxis.label,ax.title]:
            if not t.get_visible() or not t.get_text():continue
            p=t.get_window_extent()
            assert p.x0>=-1 and p.y0>=-1 and p.x1<=fig.bbox.x1+1 and p.y1<=fig.bbox.y1+1,(name,t,p)
    png=out/(name+'.png');pdf=out/(name+'.pdf')
    fig.savefig(pdf,metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(png,dpi=320,facecolor='white')
    plt.close(fig)
    with Image.open(png) as im:
        size=im.size
        im.verify()
    with pymupdf.open(pdf) as d:
        assert len(d)==1
        s=d[0].get_text()
        assert not any('\u4e00'<=q<='\u9fff' for q in s)
    return dict(png=sha(png),pdf=sha(pdf),pixels=size,data_points=n)
def bars(d,order,left,name,ablate=False):
    d=d[d.panel==configs[0]].set_index('method').loc[order]
    assert len(d)==len(order)
    fig,axs=plt.subplots(1,3,figsize=(12.5,4.25) if ablate else (16.6,5.45))
    fig.subplots_adjust(left=.061 if ablate else .047,right=.991,top=.94,bottom=.19 if ablate else .303,wspace=.29 if ablate else .266)
    metrics=[(left,1,'Worst-case loss estimate (task·s)' if left=='W_est' else 'Held-out mean loss (task·s)'),
             ('idle_fpr',100,'Idle false alarm rate (%)'),('detection',100,'Held-out timely detection rate (%)')]
    for ax,(key,scale,title) in zip(axs,metrics):
        x=np.arange(len(order))
        y=d[key].values*scale
        lo=d[key+'_low'].values*scale; hi=d[key+'_high'].values*scale
        assert np.isfinite([lo,y,hi]).all()
        b=ax.bar(x,y,width=.56 if ablate else .695,color=[palette[k] for k in order],zorder=2)
        close([p.get_height() for p in b],y)
        ax.errorbar(x,y,yerr=np.maximum([y-lo,hi-y],0),linestyle='none',elinewidth=1.2,color=ink,capsize=3.3,capthick=1.1,zorder=3)
        ax.set_xticks(x,[names[k] for k in order])
        ax.set_xlim(-.52,len(x)-.48)
        if not ablate:plt.setp(ax.get_xticklabels(),rotation=48,ha='right',rotation_mode='anchor')
        for t in ax.get_xticklabels():
            if t.get_text()==names[main]:t.set_color(C);t.set_weight('bold')
        ax.set_ylim(0,max(35,hi.max()*1.105) if key=='detection' else max(1,hi.max()*1.105))
        ax.yaxis.set_major_locator(MaxNLocator(6,min_n_ticks=4,steps=[1,2,2.5,5,10]))
        ax.grid(axis='y',color=grid,lw=.78)
        ax.tick_params(axis='x',length=0,pad=7)
        ax.set_ylabel(title);ax.set_xlabel('Method')
    return export(fig,name,len(order)*3)
def bounds(d):
    fig,axs=plt.subplots(2,2,figsize=(13.5,8.4),sharex=True)
    fig.subplots_adjust(top=.873,left=.108,bottom=.092,right=.98,hspace=.31,wspace=.30)
    order=[main,*primary[:8]]
    for ax,p in zip(axs.ravel(),configs):
        r=d[d.panel==p].set_index('method').loc[order]
        for j,m in enumerate(order):
            color=C if m==main else blue
            v=r.loc[m]
            ax.hlines(j,v.W_lo,v.W_hi,color=color,lw=2.25 if not j else 3)
            ax.plot([v.W_lo,v.W_hi],[j,j],marker='|',ls='none',color=color,ms=8,mew=1.2)
            ax.plot(v.W_est,j,'D' if not j else 'o',color=color,mec='white',mew=.8,ms=8 if not j else 7.3)
        ax.set_yticks(range(len(order)),[names[k] for k in order])
        ax.get_yticklabels()[0].set_color(C);ax.get_yticklabels()[0].set_weight('bold')
        ax.tick_params(axis='y',length=0,pad=7)
        ax.set_ylim(len(order)-.4,-.65)
        ax.grid(axis='x',color=grid,lw=.9)
        ax.set_title(labels[p],pad=9,fontsize=12.5)
        if p in configs[2:]:ax.set_xlabel('Worst-case operational loss (task·s)')
    fig.legend(handles=[Line2D([],[],color=ink,ls='none',marker='o',label=r'Mean estimate $W_{\mathrm{est}}$'),
        Line2D([],[],color=ink,lw=2.2,label=r'Mean evaluation bounds $[W_{\mathrm{lo}}, W_{\mathrm{hi}}]$')],
        loc='upper center',bbox_to_anchor=(.53,.995),ncol=2,handlelength=2.5)
    return export(fig,'bounds',len(d))
def convergence(d):
    fig,axs=plt.subplots(1,2,figsize=(12.6,4.75))
    fig.subplots_adjust(left=.072,right=.983,bottom=.16,top=.81,wspace=.22)
    for p,col,marker in zip(configs,[C,warm,blue,purple],'os^D'):
        g=d[d.panel==p].sort_values('budget')
        x=g.budget.to_numpy()/1e6
        assert len(g)==16
        for ax,y in zip(axs,['B_out','round']):
            ax.plot(x,g[y],label=labels[p],color=col,marker=marker,ms=4.8,lw=1.65,markeredgecolor='white',markeredgewidth=.42)
        axs[0].fill_between(x,g.ci_low.to_numpy(),g.ci_high.to_numpy(),color=col,alpha=.16,lw=0)
    for ax,yl in zip(axs,[r'Mean certificate bound $B_{\mathrm{out}}$ (task·s)','Mean rounds recorded']):
        ax.set_xlabel('Training budget (million episodes)')
        ax.set_ylabel(yl);ax.set_xticks([.5,1,2,3,4,5,6,7,8],['0.5','1','2','3','4','5','6','7','8'])
        ax.grid(color=grid,lw=.7)
    hs,ls=axs[0].get_legend_handles_labels()
    fig.legend(hs+[Patch(facecolor='#C7D9E7')],ls+['95% CI for bound'],loc='upper center',bbox_to_anchor=(.51,.978),ncol=5,columnspacing=1.7,fontsize=10.5)
    return export(fig,'convergence',2*len(d))
def render(d):
    out.mkdir(exist_ok=True)
    m=[main,*primary[:5],aux[0],*primary[6:8]]
    h=d['heldout']
    info={'comparison':bars(h,m,'W_est','comparison'),
          'heldout':bars(h,m,'loss','heldout'),
          'ablation':bars(h,[main,aux[1]],'W_est','ablation',True)}
    if len(d['primary'])==36:
        info.update(bounds=bounds(d['primary']),convergence=convergence(d['convergence']))
    return info
if __name__=='__main__':
    d={k:pd.read_csv(dest/(k+'.csv')) for k in ('primary','controls','heldout','convergence')}
    assert len(d['primary'])==36
    info=render(d)
    (out/'checks.json').write_text(json.dumps(info,indent=2))
    print(info)
