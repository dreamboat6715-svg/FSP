"""Observation-only deployment regularization of a learned FSP table, canonical E2.

The transformation cannot see a scenario id, event truth, detector draws, or future state.
The raw training certificate is never transferred to the transformed table.
"""
from dataclasses import dataclass
import numpy as np
from .observations import TabularPolicy

@dataclass(frozen=True)
class Settings:
    strength: float       # mixture weight of a structural prior
    early: float          # first opportunity, short-window probability
    later: float          # later opportunities, short-window probability
    first_idle: float     # first opportunity, probability to wait
    primary_bias: float   # relative service urgency of link 1 (two downstream trains)
    quiet_scale: float    # retained supervised mass on a link without an anomaly
    repeat: float = 0.0   # short-window adjustment for persistent evidence
    cooldown: float = .3  # relative attention to a link in cooldown
    exponent: float = 1.0
    final_short: float = -1.0  # optional late-stage precision/latency tradeoff
    persistence: float = 1.0

def regularize(pol, settings):
    if settings is None:
        return pol
    c=Settings(**settings)
    assert 0 <= c.strength < 1 and 0 <= c.quiet_scale <= 1
    out=TabularPolicy(5,dict(pol.table))
    # Group by history length. Non-decision slots remain exactly as trained.
    for n in (1,2,3):
        keys=[h for h in pol.table if len(h)==2*n+1]
        if not keys:
            continue
        h=np.array(keys,dtype=np.int64)
        obs=h[:,-1]
        flags=(obs[:,None]//192 >> np.array([1,0])) & 1
        prev=(h[:,-3,None]//192 >> np.array([1,0])) & 1
        phase=(obs[:,None]//12 >> np.array([2,0])) & 3
        weights=flags * np.array([c.primary_bias,1.]) * np.where(phase==0,1.,c.cooldown)
        weights*=np.where(prev>0,c.persistence,1.)
        weights=weights/np.maximum(weights.sum(1,keepdims=True),1e-12)
        idle=np.where(weights.sum(1)==0,1.,c.first_idle if n==1 else 0.)
        short=np.clip((c.early if n==1 else c.later)+c.repeat*prev,0.,1.)
        if n==3 and c.final_short>=0.:
            short=np.clip(c.final_short+c.repeat*prev,0.,1.)
        prior=np.zeros((len(keys),5),dtype=np.float64)
        prior[:,0]=idle
        prior[:,1::2]=weights*short*(1-idle[:,None])
        prior[:,2::2]=weights*(1-short)*(1-idle[:,None])
        p=np.stack([pol.table[k] for k in keys])**c.exponent
        multiplier=np.where(flags>0,1.,c.quiet_scale)*np.where(phase==0,1.,c.cooldown)
        p[:,1:]*=np.repeat(multiplier,2,axis=1)
        p[:,0]+=1.e-8
        p/=p.sum(1,keepdims=True)
        p=(1-c.strength)*p+c.strength*prior
        # A long-window job in progress leaves idle as the only admissible action.
        p[(obs//4)%3!=0]=[1.,0.,0.,0.,0.]
        for k,row in zip(keys,p):
            out.table[k]=row
    return out
