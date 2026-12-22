"""Independent finite-panel diagnostic, separate from ranking and calibration.
Compute maximum event hits at zero false alerts over deterministic, discrete-history
policies. A randomized policy with zero *expected* FP conditional on this panel
can only mix such deterministic policies. No panel labels or IDs are observations.
"""
import sys
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbtc_fsp.config import canonical_config
from cbtc_fsp.fast_sim import nb_init_state,nb_step_one_slot,nb_encode_obs_and_masks,nb_keyed_uniform,pack_params
from cbtc_fsp.rng import MECH_DETECTOR_ALERT,MECH_JOB_FAIL
from cbtc_fsp.fast_orlc import OPP_TRIE,OPP_B3_IUI,_nb_scripted_attacker
from cbtc_fsp.metrics20 import _FIXED,evaluate_fixed
from cbtc_fsp.storage20 import ROOT,TabularPolicy,put,read,hashfile,model_path,load_model
from gates20 import deploy

@njit(cache=True)
def alert(seed,t,a,y,probs,fail):
    if a==0:
        return False
    link=(a-1)//2
    window=(a-1)%2
    k=t*10+window
    if nb_keyed_uniform(seed,MECH_JOB_FAIL,link,k)<fail:
        return False
    return nb_keyed_uniform(seed,MECH_DETECTOR_ALERT,link,k)<probs[window,y]

@njit(cache=True)
def label(m,link,out):
    if link[m]==0 and out[m]!=0:
        return 5
    return link[m]

@njit(cache=True)
def counts(seeds,ip,fp,meta,probs,scripts,fail):
    bad1=np.zeros((4,5),np.int64)
    bad2=np.zeros((16,5),np.int64)
    hit2=np.zeros_like(bad2)
    mask3=np.zeros((16,5,768),np.int64)
    bad3=np.zeros((16,5,768,5),np.int64)
    hit3=np.zeros_like(bad3)
    for seed in seeds:
        for g in range(6):
            for a2 in range(5):
                st=nb_init_state(seed,ip,fp)
                od,oa,md,ma=nb_encode_obs_and_masks(ip,fp,meta,st[7],st[13],st[14],st[15],st[18],st[23],st[24])
                assert od==0 and md==1
                key=0
                matched=-1
                event=-1
                for t in range(3):
                    other=_nb_scripted_attacker(scripts[g],t,oa,ma,ip[0],ip[13])
                    od,oa,md,ma,_,_=nb_step_one_slot(seed,a2 if t==2 else 0,other,ip,fp,meta,probs,*st)
                    if t<2:
                        assert md==31 and od%192==0
                        key=key*4+od//192
                    if t==0 and a2==0:
                        for a in range(1,5):
                            y=label((a-1)//2,st[16],st[17])
                            if not (1<=y<=3) and alert(seed,1,a,y,probs,fail):
                                bad1[key,a]+=1
                    if t==1 and a2>0:
                        m=(a2-1)//2
                        y=label(m,st[16],st[17])
                        if alert(seed,2,a2,y,probs,fail):
                            if 1<=y<=3:
                                hit2[key,a2]+=1
                                matched=m
                                event=y
                            else:
                                bad2[key,a2]+=1
                    if t==2:
                        assert 0<=od<768
                        assert mask3[key,a2,od]==0 or mask3[key,a2,od]==md
                        mask3[key,a2,od]=md
                        for a3 in range(1,5):
                            if not ((md>>a3)&1):
                                continue
                            m=(a3-1)//2
                            y=label(m,st[16],st[17])
                            if alert(seed,3,a3,y,probs,fail):
                                if 1<=y<=3:
                                    if m!=matched or event!=y:
                                        hit3[key,a2,od,a3]+=1
                                else:
                                    bad3[key,a2,od,a3]+=1
    return bad1,bad2,hit2,mask3,bad3,hit3

def solve():
    cfg=canonical_config()
    n=25000
    seeds=np.arange(850000000,850000000+n,dtype=np.int64)
    b1,b2,h2,mask,b3,h3=counts(seeds,*pack_params(cfg),_FIXED,cfg.p_fail)
    assert (b1[:,1:]>0).all(), 'First-action deferral not forced on this panel'
    p=TabularPolicy(5)
    p.set_deterministic((0,),0)
    for f in range(4):
        p.set_deterministic((0,0,192*f),0)
    best_by_prefix=[]
    for key in range(16):
        h=(0,0,key//4*192,0,key%4*192)
        scores=[]
        for a in range(5):
            best3=np.where(b3[key,a]==0,h3[key,a],-1)
            scores.append(int(h2[key,a]+best3.max(axis=-1).sum()) if b2[key,a]==0 else -1)
        choice=int(np.argmax(scores))
        p.set_deterministic(h,choice)
        for z in np.flatnonzero(mask[key,choice]):
            x=int(np.argmax(np.where(b3[key,choice,z]==0,h3[key,choice,z],-1)))
            assert mask[key,choice,z]>>x & 1
            p.set_deterministic(h+(choice,int(z)),x)
        best_by_prefix.append(max(scores))
    cal=read(ROOT/'calibration.json')
    def score(mode,policy):
        x=evaluate_fixed(cfg,mode,policy,np.asarray(cal['post']),np.asarray(cal['hp']),seeds)
        return {k:x[k] for k in ('FPR','DR','L_max','false_switches','braking_prob','counts')}
    opt=score(OPP_TRIE,p)
    assert opt['counts']['fp']==0 and opt['counts']['events']==n*9
    assert opt['counts']['detected_events']==sum(best_by_prefix)
    rule=score(OPP_B3_IUI,None)
    optset=read(ROOT/'dev/locked.json')['settings']
    dev=[score(OPP_TRIE,deploy(load_model(model_path('dev',i,'Certified_FSP')),optset)) for i in range(3)]
    out=dict(n_per_script=n,seed_start=int(seeds[0]),first_stage_fp=b1.tolist(),second_stage_fp=b2.tolist(),
        best_hits_by_prefix=best_by_prefix,optimal=opt,IUI=rule,
        development_FSP={k:float(np.mean([x[k] for x in dev])) for k in ('FPR','DR','L_max')},code=hashfile(Path(__file__)))
    put(ROOT/'final/zero_fpr.json',out)
    print('Zero FP finite-panel optimum',opt['DR'],'IUI',rule['DR'],rule['FPR'],'frozen dev',out['development_FSP'])
if __name__=='__main__':
    solve()
