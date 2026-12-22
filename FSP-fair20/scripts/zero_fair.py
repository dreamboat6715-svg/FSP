"""Post-lock zero-FP diagnostic on an independent panel. No policy goes back to training."""
from zero_fpr20 import (np,counts,pack_params,_FIXED,canonical_config,TabularPolicy,
    OPP_B3_IUI,OPP_TRIE,evaluate_fixed)
from cbtc_fsp.score_fair import OUT,ROOT,LOCK,read,put,hashfile,Path,fitted,deploy,load_model

def run():
    cfg=canonical_config()
    opt=read(LOCK)['options']['FSP']
    n=50000
    seeds=np.arange(860000000,860000000+n,dtype=np.int64)
    b1,b2,h2,mask,b3,h3=counts(seeds,*pack_params(cfg),_FIXED,cfg.p_fail)
    assert (b1[:,1:]>0).all()
    p=TabularPolicy(5)
    p.set_deterministic((0,),0)
    for x in range(4):
        p.set_deterministic((0,0,x*192),0)
    totals=[]
    for key in range(16):
        h=(0,0,(key//4)*192,0,(key%4)*192)
        best3=np.where(b3[key]==0,h3[key],-1)
        values=np.where(b2[key]==0,h2[key]+best3.max(axis=-1).sum(axis=-1),-1)
        a=int(np.argmax(values))
        totals.append(int(values[a]))
        p.set_deterministic(h,a)
        for z in np.flatnonzero(mask[key,a]):
            u=int(np.argmax(best3[a,z]))
            assert mask[key,a,z]>>u & 1
            p.set_deterministic(h+(a,int(z)),u)
    cal=read(ROOT/'calibration.json')
    def score(policy=None):
        r=evaluate_fixed(cfg,OPP_TRIE if policy is not None else OPP_B3_IUI,
            policy,np.asarray(cal['post']),np.asarray(cal['hp']),seeds)
        return {k:r[k] for k in ('L_max','FPR','DR','false_switches','braking_prob','counts')}
    upper=score(p)
    assert upper['counts']['events']==9*n and upper['counts']['fp']==0
    assert upper['counts']['detected_events']==sum(totals)
    measures=dict(upper=upper,IUI=score(),prior=score(deploy(None,opt,prior=True)),
        dev_FSP=[score(deploy(load_model(fitted('dev',s,'FSP')),opt)) for s in range(3)])
    put(OUT/'zero_fpr.json',dict(measures,n=n,seed=int(seeds[0]),first=b1.tolist(),second=b2.tolist(),
        hits=totals,lock=hashfile(LOCK),code=hashfile(Path(__file__)),count_source=hashfile(Path(__file__).with_name('zero_fpr20.py'))))
    print('Zero FPR finite-panel bound',upper['DR'],'IUI',measures['IUI']['DR'],flush=True)
if __name__=='__main__': run()
