"""Fit an empirical loss/false-positive/recall frontier on paired development histories only."""
from pathlib import Path
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np, pandas as pd
from scipy.optimize import linprog
here=Path(__file__).resolve().parent
os.chdir(here)
keys=['h1','a','h2','b']
x=pd.read_csv('development.csv')
assert x['sample'].nunique()==2 and x.groupby(['sample','scenario']).n.sum().eq(17*30000).all()
assert ((x.scenario==6)==x.attacked.eq(0)).all() and (x[x.scenario!=6].attacked==x[x.scenario!=6].n).all()
assert (x.win_tp<=x.alerts).all() and (x.hit<=x.attacked).all()
assert (x.hit<=x.win_tp).all() and (x.alerts==x.blocked+x.accepted_n).all()
assert ((x.jobs==x.actions)&(x.jobs==x.returned+x.late)).all()
assert (x[x.scenario==6].hit==0).all() and (x.pos+x.neg==4*x.n).all()
assert not x.duplicated(['sample','scenario']+keys).any()
assert (x.groupby(['sample','scenario','h1','a','h2']).n.nunique()==1).all()
h=x.groupby(['sample','scenario','h1','a','h2']).n.first().groupby(level=[0,1,2,3]).sum()
assert h.groupby(level=[0,1,2]).nunique().eq(1).all() and h.groupby(level=[0,1,2]).size().eq(5).all()
assert h.groupby(level=[0,1,3]).sum().eq(30000).all()
def aggregate(s):
    v=x if s==0 else x[x['sample']==s]
    exposure=30000*v['sample'].nunique()
    t=v[v.scenario!=6].groupby(keys)[['loss','hit']].sum()/(6*exposure)
    f=v[v.scenario==6].groupby(keys)[['alarm']].sum()/exposure
    return t.join(f,how='outer').fillna(0)[['loss','alarm','hit']]
class Problem:
    def __init__(self,s=0):
        g=aggregate(s)
        root=sorted(set(z[:2] for z in g.index))
        parents=sorted(set(z[:3] for z in g.index))
        self.k=root+list(g.index);self.idx={v:i for i,v in enumerate(self.k)}
        self.groups={v:[] for v in sorted(set(z[:1] for z in root))+parents}
        for z in self.k:self.groups[z[:-1]].append(self.idx[z])
        self.A=np.zeros((len(self.groups),len(self.k)));self.y=np.zeros(len(self.groups))
        for i,(v,ids) in enumerate(self.groups.items()):
            self.A[i,ids]=1.
            if len(v)==1:self.y[i]=1.
            else:self.A[i,self.idx[v[:2]]]=-1.
        self.c=self.make(g)
    def make(self,g):
        m=np.zeros((3,len(self.k)))
        for z,s in g.iterrows():
            if z in self.idx:m[:,self.idx[z]]+=s.values
            elif z[-1]==0:m[:,self.idx[z[:2]]]+=s.values
        return m
    def solve(self,w,cap=None,maxloss=None,minhit=None):
        cons=[];rhs=[]
        for c,q in [(self.c[1],cap),(self.c[0],maxloss),(-self.c[2],None if minhit is None else -minhit)]:
            if q is not None:cons.append(c);rhs.append(q)
        r=linprog(np.array(w)@self.c,A_ub=cons or None,b_ub=rhs or None,A_eq=self.A,b_eq=self.y,bounds=(0,1),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if r.status==2:return None
        assert r.success,r.message
        assert np.max(np.abs(self.A@r.x-self.y))<1e-7
        return r.x
if __name__=='__main__':
    p=Problem()
    for w in [[1,0,0],[1,1,-0.01],[1,1,-1],[1,1,-5],[1,10,-5],[.001,.001,-1]]:
        for f in [None,0,.005,.01,.0125,.015]:
            v=p.solve(w,f)
            print(w,f,(p.c@v).round(7),[round(k,2) for k in v[:45] if k>0.00001])
