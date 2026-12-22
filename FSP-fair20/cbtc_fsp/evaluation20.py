"""Confirmed Tier B budget and confidence accounting, canonical 20-seed experiments."""
from pathlib import Path
import hashlib, math, time
import numpy as np
from .config import canonical_config
from .fast_orlc import (OPP_B0_IDLE,OPP_B1_AFS,OPP_B2_PLG,OPP_B3_IUI,OPP_B3_RAND,
                         OPP_TRIE,compile_policy_to_trie,extract_tabular_policy_from_tree,
                         nb_run_orlc_tier_b,nb_eval_pair_crn_batch)
from .fast_sim import pack_params
from .storage20 import ROOT,AB,E2_BASE,RULES,BUDGET,METHODS,save_model,load_model,model_path,hashfile,read,put
from .metrics20 import evaluate_fixed
from .defense20 import regularize

MODES=dict(zip(RULES,[OPP_B0_IDLE,OPP_B1_AFS,OPP_B2_PLG,OPP_B3_IUI,OPP_B3_RAND]))
UPPER_ALPHA=.02/(20*(10+7))
LOWER_ALPHA=.02/(20*(10*10+7*8))
JSPAN=56.25
# Hoeffding for paired differences in [-JSPAN,JSPAN]. Same allowance for every candidate.
def lower_bound(mean,n):
    return max(-JSPAN,mean-2*JSPAN*math.sqrt(math.log(1/LOWER_ALPHA)/(2*n)))

def sources():
    pkg=Path(__file__).resolve().parent
    files=[pkg/(name+'.py') for name in ['config','observations','fast_sim','fast_orlc',
        'fast_solvers','storage20','evaluation20','metrics20','defense20']]
    files.extend([ROOT/'calibration.json', ROOT/'dev/chosen.json'])
    return {p.relative_to(pkg.parent).as_posix():hashfile(p) for p in files}

def version():
    return hashlib.sha256(str(sorted(sources().items())).encode()).hexdigest()

def trie(policy,n):
    t=compile_policy_to_trie(policy,n)
    return (t.edge_start,t.edge_end,t.edge_key,t.edge_dst,t.root_obs_key,t.root_nid,t.probs,t.has_probs)

def test_seeds(g,s,n):
    base=(301000000 if g=='E2' else 401000000)+20000*s
    return np.arange(base,base+n,dtype=np.int64)

def eval_row(g,s,m,ver):
    if version()!=ver:
        raise RuntimeError('source changed after preregistration')
    t=time.monotonic()
    cfg=canonical_config()
    budget,orc,n=BUDGET[g]
    folder=ROOT/'records'/g/f'{s:02d}'
    folder.mkdir(parents=True,exist_ok=True)
    dst=folder/f'{m}.json'
    log=folder/f'{m}.npz'
    fitted=model_path(g,s,m)
    selected=ROOT/'frozen'/g/f'{s:02d}'/f'{m}.npz'
    cal=read(ROOT/'calibration.json')
    post=np.asarray(cal['post'])
    hp=np.asarray(cal['hp'])
    chosen=read(ROOT/'dev/chosen.json')
    mode=MODES.get(m,OPP_TRIE)
    prior=m=='Certified_FSP' or g=='E4'
    raw=None
    dependencies={}
    if mode==OPP_TRIE:
        dependencies[m]=hashfile(fitted)
    rivals=([('CFSP_A','Certified_FSP'),('B5_A','B5_VanFSP'),('B6_A','B6_OSMCCFR')]
             if g=='E2' else [('A_tr',m)])
    for _,name in rivals:
        dependencies[name]=hashfile(model_path(g,s,name))
    if dst.is_file():
        cached=read(dst)
        if (cached['version']!=ver or cached['dependencies']!=dependencies or
            cached['event_log_sha256']!=hashfile(log) or
            (mode==OPP_TRIE and cached['policy_sha256']!=hashfile(selected))):
            raise RuntimeError(f'Stale output detected: {dst}')
        return 'resume',g,s,m
    policy=None
    if mode==OPP_TRIE:
        train=read(fitted.with_suffix('.json'))
        if train['budget']!=budget or train.get('used',budget)!=budget:
            raise ValueError('incorrect training budget')
        raw=load_model(fitted)
        # Every ablation gets exactly the same observation-only calibration.
        policy=regularize(raw,chosen['settings']) if prior else raw
        save_model(selected,policy,None,dict(algorithm=m,raw_sha=dependencies[m],version=ver,
            settings=chosen['settings'] if prior else None))
        policy=load_model(selected)
    seeds=test_seeds(g,s,n)
    row=evaluate_fixed(cfg,mode,policy,post,hp,seeds,log)
    if m in ('Certified_FSP','Full_Alg1'):
        raw_row=evaluate_fixed(cfg,mode,raw,post,hp,seeds)
        row['before_calibration']={k:raw_row[k] for k in ('L_max','L_mean','FPR','DR',
            'braking_prob','false_switches','idle_false_switches','idle_loss')}
    # One full independent evaluation for each row, including every fixed rule.
    # No early stopping, rule reuse, or feedback from test rollouts to the policy.
    arrays=pack_params(cfg)
    tr=trie(policy,cfg.num_defender_actions)
    orlc_seed=(501000000 if g=='E2' else 601000000)+s
    result=nb_run_orlc_tier_b(1,orc,UPPER_ALPHA,-1.,orlc_seed,*arrays,mode,*tr,
                  post,hp,0,0,50000,1000,.75,1.,1,100000,400000)
    obs,par,pa,act,_,_,vhi,used,_,nodes,sup=result
    if used!=orc:
        raise ValueError(f'Incomplete evaluation {used} of {orc}')
    br=extract_tabular_policy_from_tree(obs,par,pa,act,cfg.num_attacker_actions)
    values={k:r['loss'] for k,r in row['scenarios'].items() if k!='Idle'}
    candidate_data={}
    for label,other in [('ORLC_BR',br)]+[(name,load_model(model_path(g,s,r),'A')) for name,r in rivals]:
        if other is None:
            raise ValueError('missing evaluation policy')
        dj,brk,d2,d3,sw,rej,fb=nb_eval_pair_crn_batch(seeds,*arrays,mode,*tr,post,hp,
                                                      OPP_TRIE,*trie(other,cfg.num_attacker_actions))
        if not (np.min(dj)>=-JSPAN-1e-8 and np.max(dj)<=JSPAN+1e-8):
            raise ValueError('observed paired loss outside canonical bounds')
        values[label]=float(dj.mean())
        candidate_data[label]=dict(braking_prob=float(brk.mean()),false_switches=float(sw.mean()),
                                  cooldown_rejections=float(rej.mean()),loss_sd=float(dj.std(ddof=1)))
    assert len(values)==(10 if g=='E2' else 8)
    sel=max(values,key=values.get)
    lo=lower_bound(values[sel],n)
    hi=min(cfg.J_max*vhi-cal['jlo'],cfg.J_max-cal['jlo'])
    if g=='E4':
        own=values['A_tr']
    elif m=='B4a_NomRL':
        own=values['S1']
    elif m=='B4b_DR_RL':
        own=row['L_mean']
    elif m in ('Certified_FSP','B5_VanFSP','B6_OSMCCFR'):
        own=values[{'Certified_FSP':'CFSP_A','B5_VanFSP':'B5_A','B6_OSMCCFR':'B6_A'}[m]]
    else:
        own=None
    row.update(version=ver,method=m,seed_index=s,policy_sha256=hashfile(selected) if policy else None,
        dependencies=dependencies,event_log_sha256=hashfile(log),eval_seed_start=int(seeds[0]),
        orlc_seed=orlc_seed,train_used=budget if policy else 0,orlc_used=int(used),crn_per_scenario=n,
        orlc_nodes=int(nodes),support_max=int(sup),candidate_means=values,adaptive_diagnostics=candidate_data,
        strongest_candidate=sel,W_mean=values[sel],W_lo=lo,W_hi=hi,self_eval_dJ=own,
        delta_under=None if own is None else lo-own,mean_minus_self=None if own is None else values[sel]-own,
        lower_alpha=LOWER_ALPHA,upper_alpha=UPPER_ALPHA,interval_inverted=lo>hi+1e-8,seconds=time.monotonic()-t)
    if prior:
        row['raw_training_B']=train['raw_B']
        row['raw_training_rounds']=train['rounds']
    put(dst,row)
    return 'done',g,s,m,int(used),round(time.monotonic()-t,2)
