"""Supplement to zero-origin absolute bars. Show signed paired changes in natural units."""
from pathlib import Path
import json
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib import rc_context
from summarize_fair import label,DEST

def plot(data):
    pairs=data['experiments']['tuned_primary']['paired']
    teal,clay,ink='#087f7c','#b95738','#17304a'
    with rc_context({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':10,
              'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink}):
        f=Figure(figsize=(16.7,5.6),facecolor='white')
        axes=f.subplots(1,3)
        f.subplots_adjust(left=.065,right=.989,top=.85,bottom=.32,wspace=.27)
        for ax,k,desc in zip(axes,('L_max','FPR','DR'),('Loss, baseline − FSP (task·s)',
                'False positive rate, baseline − FSP (pp)','Event detection rate, FSP − baseline (pp)')):
            z=[r for r in pairs if r['metric']==k]
            scale={'L_max':-1,'FPR':-100,'DR':100}[k]
            y=np.array([r['mean_diff']*scale for r in z])
            yerr=np.sort(np.array([[r['ci95_lo'],r['ci95_hi']] for r in z])*scale,axis=1)
            x=np.arange(len(z))
            ax.bar(x,y,color=np.where(y>0,teal,clay),width=.62,zorder=2)
            ax.vlines(x,yerr[:,0],yerr[:,1],color=ink,lw=1.1,zorder=3)
            for b in (0,1): ax.hlines(yerr[:,b],x-.11,x+.11,color=ink,lw=1.1,zorder=3)
            lo,hi=min(yerr.min(),0),max(yerr.max(),0)
            ax.set_ylim(lo-.075*(hi-lo),hi+.075*(hi-lo))
            ax.axhline(0,color=ink,lw=.85,zorder=4)
            ax.set_axisbelow(True)
            ax.grid(axis='y',color='#dce5ee',lw=.6)
            ax.set_xticks(x,[label(r['other'].removeprefix('Tuned_')) for r in z],rotation=36,ha='right',
                          rotation_mode='anchor')
            ax.set_xlabel('Method',labelpad=7)
            ax.set_ylabel(desc,labelpad=8)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
            for s in ('left','bottom'): ax.spines[s].set_color('#9cb1c7')
            for s in ('top','right'): ax.spines[s].set_visible(False)
            ax.tick_params(length=0,pad=5)
        handles=[Patch(facecolor=teal,label='FSP advantage'),Patch(facecolor=clay,label='Baseline advantage'),
                 axes[0].errorbar([np.nan],[np.nan],yerr=[0.],color=ink,fmt='none',capsize=3,label='95% paired CI')]
        f.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.992),ncols=3,frameon=False)
        f.savefig(DEST/'paired_difference.png',dpi=300)
        f.savefig(DEST/'paired_difference.pdf',metadata={'CreationDate':None})
if __name__=='__main__':
    plot(json.loads((DEST/'summary20.json').read_text(encoding='utf8')))
