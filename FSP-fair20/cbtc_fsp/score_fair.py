"""Independent, paired evaluation of every frozen method and ablation.
Outputs include the raw event log, response, search provenance and per-candidate losses.
"""
from functools import lru_cache
import time,math
import numpy as np
from .fair_spec import *
from .cal_fair import histories
from .refine_fair import deploy_refined as deploy
from .evaluation20 import (trie, canonical_config,pack_params,nb_run_orlc_tier_b,
    extract_tabular_policy_from_tree,nb_eval_pair_crn_batch,OPP_TRIE,OPP_B0_IDLE,OPP_B1_AFS,
    OPP_B2_PLG,OPP_B3_IUI,OPP_B3_RAND,evaluate_fixed)
from .fast_orlc import OPP_UNIFORM, OPP_SCRIPT_S1

RULE_MODES={'Passive':OPP_B0_IDLE,'Random':OPP_UNIFORM,'AFS':OPP_B1_AFS,
            'IUI':OPP_B3_IUI,'IUI_Rand':OPP_B3_RAND,'PLG_old':OPP_B2_PLG}
ALL=MAIN+EXTRA
COMMON={'E2':('FSP','Visit_FSP','OS_MCCFR','FSP_FQI','Adaptive_FTRL','NFSP'),
        'E4':tuple(ABL)}
LOCK=OUT/'refined'/'lock.json'
SPAN=56.25
MAX_ROWS=80
MAX_CANDIDATES=20
UP=.02/(20*MAX_ROWS)
LOW=.02/(20*MAX_ROWS*MAX_CANDIDATES)
def choices(g):
    if g=='E4':
        return list(ABL)+['Gate_'+m for m in ABL]
    return (list(ALL+EXT)+['Tuned_'+m for m in ALL]+['Same_'+m for m in ALL if m!='FSP']+
            ['PriorOnly','UniformCal']+['Fallback_'+m for m in DEVS]+['UniformFull'])
def spec(m,lock):
    opt=lock['options']['FSP']
    if m=='PriorOnly': return None,opt,dict(prior=True)
    if m=='UniformFull': return None,opt,dict(uniform=True,fill=True)
    if m=='UniformCal': return 'FSP',opt,dict(uniform=True,fill=False)
    prefix,_,key=m.partition('_')
    if prefix=='Tuned': return key,lock['options'][key],{}
    if prefix=='Fallback': return key,opt,dict(fill=not opt.get('fill',False))
    if prefix in ('Same','Gate'): return key,opt,{}
    return m,None,{}
def version():
    files=['cbtc_fsp/'+x+'.py' for x in ('fair_spec','storage20','config','observations','fast_sim',
           'fast_orlc','metrics20','evaluation20','fair_common','cal_fair','score_fair')]
    return digest(files+['cbtc_fsp/refine_fair.py','scripts/score_run_fair.py','results/fair/dev/lock.json',
                         'results/fair/refined/lock.json','results/run20/calibration.json'])
def test_seeds(g,s,n,holdout=False):
    base=(610000000 if g=='E2' else 650000000)+s*20000+n*int(holdout)
    return np.arange(base,base+n,dtype=np.int64)
def path(kind,g,s,m,ext='.json'):
    return OUT/kind/g/f'{s:02d}'/(m+ext)
def lower(mean,n):
    return max(-SPAN,mean-2.*SPAN*math.sqrt(math.log(1./LOW)/(2*n)))
@lru_cache(maxsize=11)
def compiled(g,s,m,sha):
    file=fitted(g,s,m)
    assert hashfile(file)==sha
    obj=load_model(file,'A')
    assert obj is not None
    return trie(obj,9)
def dependencies(g,s,base):
    names=set(COMMON[g])
    if base and base not in RULE_MODES: names.add(base)
    return {m:hashfile(fitted(g,s,m)) for m in sorted(names)}

def evaluate(g,s,m,ver):
    t=time.monotonic()
    assert ver==version()
    cfg=canonical_config()
    budget,orc,n=BUDGET[g]
    dst=path('records',g,s,m)
    log=dst.with_suffix('.npz')
    resp=path('responses',g,s,m,'.npz')
    frozen=path('frozen',g,s,m,'.npz')
    base,opt,kw=spec(m,read(LOCK))
    dep=dependencies(g,s,base)
    mode=RULE_MODES.get(m,OPP_TRIE)
    if dst.exists():
        cache=read(dst)
        assert cache['version']==ver and cache['dependencies']==dep and cache['orlc_used']==orc
        assert cache['event_log_sha256']==hashfile(log) and cache['response_sha256']==hashfile(resp)
        if mode==OPP_TRIE: assert cache['policy_sha256']==hashfile(frozen)
        return 'resume',g,s,m
    cal=read(ROOT/'calibration.json')
    post,hp=np.asarray(cal['post']),np.asarray(cal['hp'])
    policy=None
    train=None
    coverage=None
    if mode==OPP_TRIE:
        raw=None
        if base:
            fit=fitted(g,s,base)
            train=read(fit.with_suffix('.json'))
            assert train['code']==digest(train_sources(base)) and train['used']==train['budget']==budget
            raw=load_model(fit)
            covered=sum(key in raw.table for key,mask in histories().items() if mask==31)
            coverage=covered/sum(v==31 for v in histories().values())
        policy=deploy(raw,opt,**kw)
        save_model(frozen,policy,None,dict(method=m,base=base,version=ver,raw=dep.get(base),option=opt,flags=kw))
        policy=load_model(frozen)
    seeds=test_seeds(g,s,n)
    row=evaluate_fixed(cfg,mode,policy,post,hp,seeds,log)
    arrays=pack_params(cfg)
    tr=trie(policy,cfg.num_defender_actions)
    rseed=(710000000 if g=='E2' else 730000000)+s
    result=nb_run_orlc_tier_b(1,orc,UP,-1.,rseed,*arrays,mode,*tr,post,hp,0,0,50000,
                   cfg.default_support_bounds()[1],.75,1.,1,100000,400000)
    obs,par,pa,act,_,_,vhi,used,_,nodes,sup=result
    assert used==orc
    br=extract_tabular_policy_from_tree(obs,par,pa,act,cfg.num_attacker_actions)
    save_model(resp,None,br,dict(version=ver,used=int(used),seed=rseed,vhi=float(vhi)))
    values={k:r['loss'] for k,r in row['scenarios'].items() if k!='Idle'}
    cand={name:compiled(g,s,name,dep[name]) for name in COMMON[g]}
    cand['ORLC_BR']=trie(br,9)
    diag={}
    def paired(use,otype,other):
        dj,brk,_,_,sw,rej,_=nb_eval_pair_crn_batch(use,*arrays,mode,*tr,post,hp,otype,*other)
        assert dj.min()>=-SPAN-1.e-8 and dj.max()<=SPAN+1.e-8 and np.isfinite(dj).all()
        return float(dj.mean()),dict(braking_prob=float(brk.mean()),false_switches=float(sw.mean()),
              cooldown_rejections=float(rej.mean()),loss_sd=float(dj.std(ddof=1)))
    for name,other in cand.items():
        values[name],diag[name]=paired(seeds,OPP_TRIE,other)
    assert len(values)==7+len(COMMON[g])<=MAX_CANDIDATES
    sel=max(values,key=values.get)
    common=max(values[k] for k in values if k!='ORLC_BR')
    test=test_seeds(g,s,n,True)
    mode2,other=(OPP_TRIE,cand[sel]) if sel in cand else (OPP_SCRIPT_S1+int(sel[1])-1,trie(None,9))
    confirmed,confirm_diag=paired(test,mode2,other)
    lo=lower(values[sel],n)
    hi=min(cfg.J_max*vhi-cal['jlo'],cfg.J_max-cal['jlo'])
    own=None
    if m!='UniformCal':
        if base in COMMON[g]: own=values[base]
        elif base=='Nominal_Q': own=values['S1']
        elif base in ('Mixed_Q','PPO','EqualMix'): own=row['L_mean']
    with np.load(log) as archive:
        actions=archive['actions'][:6]
        launches=np.bincount(actions.ravel(),minlength=5)
        assert sum(launches[1:])==row['counts']['jobs']
    row.update(version=ver,method=m,base=base,seed_index=s,policy_sha256=hashfile(frozen) if policy is not None else None,
        dependencies=dep,event_log_sha256=hashfile(log),response_sha256=hashfile(resp),eval_seed_start=int(seeds[0]),
        orlc_seed=rseed,train_used=budget if train else 0,orlc_used=int(used),crn_per_scenario=n,
        orlc_nodes=int(nodes),support_max=int(sup),candidate_means=values,adaptive_diagnostics=diag,
        strongest_candidate=sel,W_common=common,W_mean=values[sel],W_lo=lo,W_hi=hi,self_eval_dJ=own,
        delta_under=None if own is None else lo-own,mean_minus_self=None if own is None else values[sel]-own,
        lower_alpha=LOW,upper_alpha=UP,interval_inverted=lo>hi+1e-8,seconds=time.monotonic()-t,
        confirmation_seed=int(test[0]),W_holdout=confirmed,confirmation_diagnostics=confirm_diag,
        raw_history_coverage=coverage,actions=launches.tolist(),jobs_per_episode=float(sum(launches[1:])/(6*n)),
        short_per_episode=float((launches[1]+launches[3])/(6*n)),long_per_episode=float((launches[2]+launches[4])/(6*n)))
    assert ver==version()
    put(dst,row)
    return 'done',g,s,m,int(used),round(time.monotonic()-t,1)
