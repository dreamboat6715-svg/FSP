"""Two English panels. The left shows performance, the right distinguishes the bound."""
from tier_a import HERE,GROUPS,KNOTS,sha,np,pd,json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator
from PIL import Image

def main():
    verified=json.loads((HERE/'verified.json').read_text())
    assert verified['status']=='passed'
    assert sha(HERE/'convergence.csv')==verified['tables']['convergence.csv']
    table=pd.read_csv(HERE/'convergence.csv')
    assert len(table)==80 and table.n.eq(100).all()
    mpl.rcParams.update({'font.family':['Arial','DejaVu Sans'],'font.size':12,'axes.labelsize':14,
        'xtick.labelsize':11,'ytick.labelsize':11,'axes.edgecolor':'#708798','axes.linewidth':.9,
        'text.color':'#192f40','axes.labelcolor':'#192f40','xtick.color':'#2d485f',
        'ytick.color':'#2d485f','xtick.major.size':3.5,'ytick.major.size':3.5,
        'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
        'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
    fig,axes=plt.subplots(1,2,figsize=(13.8,5.6),dpi=115)
    fig.subplots_adjust(left=.075,right=.982,top=.815,bottom=.16,wspace=.235)
    colors=['#00786c','#c6611d','#336dba','#7352a2']
    markers=['o','^','s','D']
    labels=['Cert-FSP (δ = 0.05)','Cert-FSP (δ = 0.20)','FSP-Q','OS-MCCFR']
    records=[]
    for j,a in enumerate(axes):
        a.set_xscale('log')
        a.set_xlim(18,2240)
        a.set_xticks([20,50,100,200,500,1000,2000],['20','50','100','200','500','1,000','2,000'])
        a.xaxis.set_minor_locator(NullLocator())
        a.set_xlabel('Training episodes (thousands)',labelpad=10)
        a.grid(True,which='major',lw=.75,color='#dee7ed')
        if j==0:
            a.set_yscale('log')
            a.set_ylim(.009,22.)
            a.set_yticks([.01,.03,.1,.3,1,3,10,20],['0.01','0.03','0.1','0.3','1','3','10','20'])
            a.yaxis.set_minor_locator(NullLocator())
            a.set_ylabel('Mean exact gap (task·s)',labelpad=9)
        else:
            a.set_ylim(0,41.)
            a.set_yticks(np.arange(0,41,5))
            a.set_ylabel('Mean gap and upper bound (task·s)',labelpad=10)
        for i,(m,d) in enumerate(GROUPS if j==0 else GROUPS[:2]):
            z=table[table.method.eq(m)&table.delta.eq(d)].sort_values('episodes')
            assert list(z.episodes)==KNOTS
            xs=z.episodes.to_numpy()/1000.
            for metric in (['gap'] if j==0 else ['gap','B_out']):
                upper=(metric=='B_out')
                y=z[metric+'_mean'].to_numpy()
                lo=z[metric+'_lo'].to_numpy();hi=z[metric+'_hi'].to_numpy()
                assert np.all((lo<=y)&(y<=hi)&(lo>0))
                a.fill_between(xs,lo,hi,lw=0,color=colors[i],alpha=.17,zorder=1)
                line,=a.plot(xs,y,marker=markers[i],ls=(0,(5.,2.5)) if upper else '-',lw=1.8,
                             ms=4.8 if i==0 else 4.7,mew=1.1,mec=colors[i],
                             mfc='white' if upper else colors[i],c=colors[i],zorder=4-i*.1)
                np.testing.assert_array_equal(line.get_ydata(),y)
                assert len(line.get_xdata())==20
                records.append((m,d,metric))
    legend=[Line2D([],[],marker=mk,ms=6.2,mec=c,mfc=c,color=c,label=lab,lw=1.8)
            for mk,c,lab in zip(markers,colors,labels)]
    legend.append(Patch(facecolor='#c8d8e5',edgecolor='none',label='95% CI'))
    fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.514,.985),
               ncol=len(legend),frameon=False,fontsize=12.4,columnspacing=1.8,
               handletextpad=.7,handlelength=2.1)
    ink='#294660'
    axes[1].legend(handles=[Line2D([],[],marker='o',mfc=ink,mec=ink,ms=5.2,lw=1.7,c=ink,label='Exact gap'),
                              Line2D([],[],marker='o',mfc='white',mec=ink,ms=5.2,lw=1.7,c=ink,
                                     ls=(0,(5,2.5)),label=r'Certificate $B_{\mathrm{out}}$')],
                   loc='upper right',frameon=False,fontsize=11.6,handlelength=3)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for txt in fig.findobj(mpl.text.Text):
        if not txt.get_visible() or not txt.get_text():continue
        assert not any('\u4e00'<=c<='\u9fff' for c in txt.get_text())
        box=txt.get_window_extent(renderer)
        if box.width>0 and box.height>0:
            assert fig.bbox.contains(box.x0,box.y0) and fig.bbox.contains(box.x1,box.y1),txt.get_text()
    assert len(records)==8
    fig.savefig(HERE/'convergence.png',dpi=360)
    fig.savefig(HERE/'convergence.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    with Image.open(HERE/'convergence.png') as img:
        dims=img.size
        img.verify()
    assert dims[0]>=4900 and dims[1]>=2000
    import fitz
    with fitz.open(HERE/'convergence.pdf') as pdf:
        page=pdf[0]
        assert len(pdf)==1 and len(page.get_drawings())>100 and len(page.get_images())==0
        assert 'Mean exact gap' in page.get_text() and 'Training episodes' in page.get_text()
        for word in page.get_text('words'):
            assert page.rect.contains(fitz.Rect(word[:4]))
    result=dict(verified=True,plots=2,series=8,unique_summaries=80,points_per_line=20,
                png_dimensions=dims,hashes={q:sha(HERE/q) for q in ['convergence.csv','convergence.png','convergence.pdf']})
    (HERE/'figure_checks.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('Curve render and vector-output checks passed.')
if __name__=='__main__':main()
