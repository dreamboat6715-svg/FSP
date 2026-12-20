"""Replot the verified method means and seed bootstrap intervals on zero-based bar axes."""
import numpy as np
import matplotlib as mpl
from draw_english import plt,D,primary,abl,byseed,estimates,main,names,M,means,metrics,scale
out=D/'english'/'bars'
out.mkdir(parents=True,exist_ok=True)
ink='#1e3549'
teal='#007f73'
slate='#6c8fac'
mpl.rcParams.update({'axes.labelcolor':ink,'font.size':12,'axes.labelsize':14,'xtick.labelsize':11,
                     'ytick.labelsize':11.5,'axes.edgecolor':'#688092','axes.linewidth':.8,
                     'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.axisbelow':True,'svg.hashsalt':'fsp-bar-20261219'})
axis_labels=['Mean operational loss (task·s)','False positive rate (%)','Detection rate (%)']
def bars(ablation=False):
    ids=[primary,abl] if ablation else main
    tags=['FSP_One','Abl_NoFSP'] if ablation else names
    measured=np.stack([estimates(byseed.loc[m]) for m in ids])
    for i,m in enumerate(ids):
        target=means.loc[m].loc[metrics,['mean','lo','hi']].values*scale[:,None]
        np.testing.assert_allclose(measured[i],target,rtol=0,atol=1e-10)
    palette=([teal,slate] if ablation else [teal,'#ce7644','#4979a9','#8977af','#c09b4c','#63788c'])
    ticks=[np.arange(0,26,5),np.arange(0,1.21,.2) if ablation else np.arange(6),np.arange(0,101,20)]
    fig,axes=plt.subplots(1,3,figsize=(15.6,4.65 if ablation else 5.25),dpi=120)
    fig.subplots_adjust(left=.055,right=.986,bottom=.173 if ablation else .275,top=.948,wspace=.258)
    for j,ax in enumerate(axes):
        mean,lo,hi=measured[:,j].T
        x=np.arange(len(tags));ymax=ticks[j][-1]
        rects=ax.bar(x,mean,width=.55 if ablation else .71,color=palette,edgecolor='none',zorder=2)
        ax.errorbar(x,mean,yerr=np.stack([mean-lo,hi-mean]),fmt='none',ecolor=ink,elinewidth=1.1,
                    capsize=4.5 if ablation else 3.4,capthick=1.05,zorder=3)
        ax.set_xlim((-.56,1.56) if ablation else (-.57,5.57))
        ax.set_ylim(0,1.26 if ablation and j==1 else ymax)
        ax.set_yticks(ticks[j])
        if ablation and j==1:ax.set_yticklabels(['0']+[f'{x:.1f}' for x in ticks[j][1:]])
        ax.set_ylabel(axis_labels[j],labelpad=9)
        ax.set_xlabel('Method',labelpad=7 if ablation else 6)
        ax.set_xticks(x,tags)
        ax.tick_params(axis='x',length=0,pad=8,labelsize=12 if ablation else 11.2)
        ax.tick_params(axis='y',length=3.2,pad=5)
        for k,label in enumerate(ax.get_xticklabels()):
            if not ablation:
                label.set_ha('right');label.set_rotation(33);label.set_rotation_mode('anchor')
            if k==0:label.set_weight('bold');label.set_color('#00695e')
        ax.grid(True,axis='y',lw=.75,color='#dae4e9')
        for k,(value,top) in enumerate(zip(mean,hi)):
            dec=5 if ablation else 3
            ax.annotate(f'{value+1e-11:.{dec}f}',(k,top),xytext=(0,5),textcoords='offset points',
                        ha='center',va='bottom',color='#00695e' if k==0 else ink,
                        bbox=dict(boxstyle='square,pad=0.035',facecolor='white',edgecolor='none'),
                        fontweight='bold' if k==0 else 'normal',fontsize=12.9 if ablation else 10.7)
        assert ax.get_ylim()[0]==0
        np.testing.assert_allclose([r.get_height() for r in rects],mean)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for ax in axes:
        for ts in (ax.get_xticklabels(), ax.texts):
            for l,r in zip(ts,ts[1:]):
                if ts==ax.texts: assert not l.get_window_extent(renderer).overlaps(r.get_window_extent(renderer))
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text():continue
        assert not any('\u4e00'<=c<='\u9fff' for c in t.get_text())
        b=t.get_window_extent(renderer)
        if b.width>0 and b.height>0:assert fig.bbox.contains(b.x0,b.y0) and fig.bbox.contains(b.x1,b.y1),t.get_text()
    stem='02_ablation' if ablation else '01_comparison'
    fig.savefig(out/(stem+'_preview.png'),dpi=108)
    fig.savefig(out/(stem+'.png'),dpi=360)
    fig.savefig(out/(stem+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(out/(stem+'.svg'),metadata={'Date':None})
    plt.close(fig)
if __name__=='__main__':
    bars();bars(True)
