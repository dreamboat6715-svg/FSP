"""Second development round. Compare signal-specific deferral and common fallback."""
import numpy as np
from .cal_fair import inputs,apply_gate,grid

def apply_refine(data,opt,prior=False):
    out=apply_gate(data,opt,prior)
    if 'dual' not in opt: return out
    for t,keys,flags,prev,phase,first,p in data:
        if t==1:
            for k,both in zip(keys,flags[:,0]&flags[:,1]):
                if both:
                    a=opt['dual']
                    out.table[k]=np.array([1.-a,0.,0.,a,0.])
        elif t==3:
            # Current evidence, past visible flags and reported outcome only.
            q=np.stack([out.table[k] for k in keys])
            if opt['late2']:
                idx=(flags[:,1]==1)&(flags[:,0]==1)&(phase[:,0]!=0)
                transfer=q[idx,1:3].sum(1)*.95
                q[idx,1:3]*=.05
                q[idx,4]+=transfer
            if opt['defer']:
                idx=(flags[:,0]==0)&(flags[:,1]==1)&(first[:,1]==1)&(prev[:,1]==0)
                q[idx,0]+=q[idx,3:].sum(1)
                q[idx,3:]=0.
            if opt['retry']:
                idx=(flags[:,0]==1)&(phase[:,0]!=0)&(flags[:,1]==0)
                transfer=q[idx,1]*.95
                q[idx,1]*=.05
                q[idx,2]+=transfer
            out.table.update(zip(keys,q))
    return out

def deploy_refined(raw,opt,fill=None,uniform=False,prior=False):
    if opt is None:
        assert not (uniform or prior)
        return raw
    complete=opt.get('fill',False) if fill is None else fill
    return apply_refine(inputs(raw,complete,uniform,prior),opt,prior)

def extended_grid():
    old=list(grid())[1]
    for a,b in [(0.,0.),(.1,.1),(.25,.25),(0.,1.),(1.,0.),(.15,1.),(.5,.05)]:
        for middle,final in [(.95,.9),(.99,.98)]:
            for switch,wait,repeat in [(0,0,0),(1,0,0),(1,1,0),(1,0,1)]:
                yield dict(old,middle=middle,final=final,repeat_long=1.,start=a,dual=b,
                    late2=switch,defer=wait,retry=repeat,fill=True)
