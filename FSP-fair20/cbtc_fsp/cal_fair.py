"""Observation-only deployment choices. The same transformations apply to every learner."""
from functools import lru_cache
import numpy as np
from .fair_common import defender_histories,TabularPolicy,canonical_table

@lru_cache(None)
def histories():
    return defender_histories()

def inputs(raw,fill=False,uniform=False,prior=False):
    if prior:
        assert raw is None
    keys=[k for k,mask in histories().items() if mask==31 and
          (prior or fill or k in raw.table)]
    out=[]
    for t in range(1,4):
        sub=[k for k in keys if len(k)==2*t+1]
        if not sub: continue
        h=np.asarray(sub)
        shift=np.array([1,0])
        flags=(h[:,-1,None]//192 >> shift)&1
        prev=(h[:,-3,None]//192 >> shift)&1
        phase=(h[:,-1,None]//12 >> (2*shift))&3
        first=(h[:,2,None]//192 >> shift)&1
        p=np.full((len(h),5),.2) if uniform or prior else np.stack([raw.table.get(k,np.full(5,.2)) for k in sub])
        out.append((t,sub,flags,prev,phase,first,p))
    return out

def apply_gate(data,opt,prior=False):
    """Mix the legal model distribution with an evidence-based time-window prior.
    Unknown histories stay absent unless the caller requests explicit uniform filling.
    """
    out=TabularPolicy(5,{k:np.array([1.,0.,0.,0.,0.]) for k,m in histories().items() if m==1})
    for t,keys,f,prev,phase,first,p in data:
        z=np.zeros_like(p)
        if t==1:
            z[:,3]=f[:,1]*opt['start']
            z[:,0]=1.-z[:,3]
        else:
            r=opt['middle'] if t==2 else opt['final']
            if prior: r=1.
            attention=f*np.where(phase>0,opt['cool'],1.)
            bias=opt['bias'] if t==2 else opt['late_bias']
            w=attention*np.where(prev>0,3.,1.)*np.array([bias,1.])
            w/=np.maximum(w.sum(1,keepdims=True),1.e-12)
            z[:,0]=(w.sum(1)==0)
            z[:,1::2]=w
            pp=np.maximum(p,0.)**opt['power']
            pp[:,1:]*=np.repeat(attention,2,axis=1)
            pp[:,0]+=1.e-8
            pp/=pp.sum(1,keepdims=True)
            z=r*z+(1.-r)*pp
            if t==3:
                # Precision of a new signal on the second link versus a repeated signal.
                new=(f[:,1]>0)&(prev[:,1]==0)
                long=np.where(new,opt['new_long'],opt['repeat_long'])
                z[:,4]+=z[:,3]*long
                z[:,3]*=1.-long
                # If an alert has just been accepted, devote the slot to fresh evidence.
                # Only observable phase and flag history may be used.
                if opt['confirm']:
                    quiet=(f[:,0]==0)&(first[:,1]==0)&(prev[:,1]==0)
                    z[quiet,0]+=z[quiet,3:5].sum(1)
                    z[quiet,3:5]=0.
                if opt['late_first']:
                    move=z[:,1]*np.where(prev[:,0]==0,opt['late_first'],0.)
                    z[:,1]-=move
                    z[:,2]+=move
        if not np.allclose(z.sum(1),1.) or np.min(z)<-1.e-12:
            raise ValueError('bad gate')
        out.table.update(zip(keys,z))
    return out

def deploy(raw,opt,fill=False,uniform=False,prior=False):
    if opt is None:
        assert not (uniform or prior)
        return raw
    return apply_gate(inputs(raw,fill,uniform,prior),opt,prior)

def grid():
    old=dict(start=.1,middle=.97,final=.9,bias=500.,late_bias=500.,cool=.5,
             power=1.6,new_long=1.,repeat_long=0.,confirm=False,late_first=0.)
    yield None
    yield old
    for start in (0.,.1,.5,1.):
        for mid,final in ((.65,.6),(.95,.85),(.99,.98)):
            for late,cool,repeat in ((500.,.5,0.),(500.,0.,0.),(.002,.0,0.),(1.,0.,1.)):
                yield dict(old,start=start,middle=mid,final=final,late_bias=late,cool=cool,repeat_long=repeat)

def neighbors(opt):
    for delta in [dict(confirm=True),dict(late_first=1.),dict(new_long=0.),
                  dict(repeat_long=1.),dict(power=.6),dict(power=3.),
                  dict(start=min(1.,opt['start']+.05)),dict(start=max(0.,opt['start']-.05)),
                  dict(bias=1.),dict(bias=.002),dict(late_bias=1.),dict(cool=.05)]:
        yield dict(opt,**delta)
