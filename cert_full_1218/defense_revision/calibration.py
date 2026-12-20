"""Reconstruct the pilot trade-off around the 0.59 anchor.
This diagnostic is excluded from every test estimate. Only the visible symbols
are decoded. All simulator losses enter as offline response totals."""
from pathlib import Path
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
os.chdir(Path(__file__).resolve().parent)
import pandas as pd,numpy as np
r=pd.read_csv('frontier_raw.csv')
votes=pd.read_csv('tables/support.csv')
votes=votes[votes.flag==1].p_short0
def flag(x,j):return ((x-1)//(144 if j==0 else 1)//48)%3
def phase(x,j):return ((x-1)//(144 if j==0 else 1)//12)%4
def run(seed):
    g=r[(r['sample']==seed)&(r.scenario<6)].copy()
    u,v,w,z=flag(g.h1,0),flag(g.h1,1),flag(g.h2,0),flag(g.h2,1)
    action2=((w==2)&(u!=2)&(phase(g.h2,0)==0)).astype(int)+3*((w==0)&(u==0)&(z==2)&(phase(g.h2,1)==0)).astype(int)
    use=g.b.eq(action2)
    metrics=['loss','false_sw','brake','stop','cool_hit','unfinished']
    rates=[]
    form=[('no_early_check',(g.a==(u==2).astype(int)).astype(float)),
          ('efficient',(g.a==(1+2*((u==0)&(v!=0)).astype(int))).astype(float))]
    for p in [0.,.30,.50,.55,.57,.58,.59,.595,.60,.61,.63,.65,.70,.80,1.,.8*.59+.2*votes.mean()]:
        a=g.a.eq(1).astype(float)
        d=u.eq(1)&v.eq(0)
        a[d]=g.a.map({0:1-p,1:p}).fillna(0.)[d]
        form.append(('anchor_'+str(p) if p in [0.,.30,.50,.55,.57,.58,.59,.595,.60,.61,.63,.65,.70,.80,1.] else 'shrunk_mean_pilot',a))
    for label,a in form:
        weight=a*use
        np.testing.assert_allclose((weight*g.n).groupby(g.scenario).sum(),30000,rtol=0,atol=1e-6)
        scores=g[metrics].multiply(weight,axis=0).sum()/180000
        rates.append(dict(seed=seed,design=label,**scores.to_dict()))
    return rates
d=pd.DataFrame(run(3275)+run(3276))
d.to_csv('tables/calibration.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
print(d.groupby('design').mean(numeric_only=True).loc[['anchor_0.58','anchor_0.59','anchor_0.6','shrunk_mean_pilot']].to_string())
