"""Canonical observation/action alphabet for the three control opportunities.
Only publicly observable inputs are enumerated, without accessing test records.
"""
import numpy as np
from .observations import TabularPolicy

def defender_histories():
    root=(0,)
    table={root:1}
    def visit(prefix, phases, pending):
        for f in range(4):
            yield f*192+(phases[0]*4+phases[1])*12+8*int(pending>0)
    def extend(hist, phases, pending):
        table[hist]=1 if pending else 31
        if len(hist)>=7:
            return
        for a in (range(1) if pending else range(5)):
            # S returns within the same slot; L consumes the next one too.
            done=pending or (a if a%2 else 0)
            busy=a if a and a%2==0 else 0
            for result in ((1,2,3) if done else (0,)):
                new=list(phases)
                if result==2:
                    new[(done-1)//2]=3
                for obs in visit(hist,new,busy):
                    extend(hist+(a,obs+result),tuple(new),busy)
    for f in range(4):
        extend((0,0,f*192),(0,0),0)
    return table

def canonical_table(raw,fill=True):
    """Project a tabular policy to actual decision slots. Missing histories use uniform feasible moves."""
    table=TabularPolicy(5)
    for h,mask in defender_histories().items():
        if mask==1:
            w=np.array([1.,0.,0.,0.,0.])
        else:
            p=raw.table.get(h)
            if p is None and not fill:
                continue
            w=np.full(5,.2) if p is None else np.asarray(p,dtype=float).copy()
            if not (np.isfinite(w).all() and w.shape==(5,) and (w>=-1e-10).all()):
                raise ValueError('nonfinite or negative probabilities')
            w=np.maximum(w,0)
            w=w/w.sum() if w.sum()>1e-12 else np.full(5,.2)
        table.table[h]=w
    return table
