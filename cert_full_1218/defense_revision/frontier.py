"""Finite-panel defender sequence-form linear program, with independent replay.
No access to labels at inference. Coefficients use six equally weighted fixtures.
"""
from pathlib import Path
import os
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np,pandas as pd
from scipy.optimize import linprog
root=Path(__file__).resolve().parent
df=pd.read_csv(root/'frontier_raw.csv')
cost=['loss','brake','stop','false_sw','cool_hit','unfinished','actions']
assert df.groupby(['scenario','sample']).n.sum().eq(17*30000).all()
assert len(df.groupby(['scenario','sample']))==14
assert not df.duplicated(['sample','scenario','h1','a','h2','b']).any()
assert (df.groupby(['sample','scenario','h1','a','h2']).n.nunique()==1).all()
h=df.groupby(['sample','scenario','h1','a','h2']).n.first().groupby(level=[0,1,2,3]).sum()
assert h.groupby(level=[0,1,2]).nunique().eq(1).all()
assert h.groupby(level=[0,1,2]).size().eq(5).all()
assert h.groupby(level=[0,1,3]).sum().eq(30000).all()
keys=['h1','a','h2','b']
# Use the union of action masks solely for replay. Unseen rows use idle.
def agg(num,normal=False):
    g=df[(df['sample']==num)&((df.scenario==6) if normal else (df.scenario<6))]
    return g.groupby(keys)[cost].sum()/(30000*(1 if normal else 6))
def solve(num,other):
    G=agg(num)
    targets={i:agg(i) for i in [num,other]}
    pairs=sorted(set(z[:2] for z in G.index))
    idx={v:i for i,v in enumerate(pairs+list(G.index))}
    parents=sorted(set(z[:3] for z in G.index))
    roots=sorted(set(x[0] for x in pairs))
    n=len(idx); A=np.zeros((len(roots)+len(parents),n)); rhs=np.zeros(len(A))
    for i,r in enumerate(roots):
        for a in range(5):A[i,idx[(r,a)]]=1.
        rhs[i]=1.
    for i,p in enumerate(parents,len(roots)):
        A[i,idx[p[:2]]]=-1
        for b in range(5):
            if p+(b,) in idx:A[i,idx[p+(b,)]]=1
    def coef(T):
        M=np.zeros((len(cost),n))
        for z,row in T.iterrows():
            if z in idx:M[:,idx[z]]+=row.to_numpy()
            elif z[-1]==0 and z[:2] in idx:M[:,idx[z[:2]]]+=row.to_numpy()
            elif z[-1]==0 and z[1]==0 and z[:2] not in idx:
                raise AssertionError('unseen first observation')
        return M
    C=coef(G);H=coef(targets[other])
    def lp(j,cap=None,br=None):
        rows=[];lims=[]
        for a,b in [(3,cap),(1,br)]:
            if b is not None:rows.append(C[a]);lims.append(b)
        r=linprog(C[j],A_ub=rows or None,b_ub=lims or None,A_eq=A,b_eq=rhs,bounds=(0,1),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert r.success,r.message
        assert max(abs(A@r.x-rhs))<=1e-8
        return r.x
    def export(x,name):
        output=[]
        for v,M in [(num,C),(other,H)]:
            a=dict(zip(cost,M@x))
            output.append(dict(fit=num,test=v,objective=name,**a))
        return output
    res=[]
    for j,m in enumerate(cost):res+=export(lp(j),'min_'+m)
    floor=C[1]@lp(1)
    for f in [0,.001,.003,.005,.01,.015,.02,.03,.04,.05,.075,.10,.125,.15,.175,.20,.225,.25,.275,.30,.35,.40,.45,.50,.60,1.,2.]:
        res+=export(lp(0,f),'limit_'+str(f))
    res+=export(lp(0,br=floor+1e-10),'brake_first')
    return res
z=pd.DataFrame(solve(3275,3276)+solve(3276,3275))
z.to_csv(root/'frontier.csv',index=False,float_format='%.12g')
print(z.query("fit==3275 and test==3275").iloc[[0,1,3,7,11,13,17,20,24,27,32,34]].round(6).to_string(index=False))
