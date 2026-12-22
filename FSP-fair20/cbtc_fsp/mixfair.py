"""Restricted six-column minimax baseline. No hidden observation of scenario at deployment."""
import numpy as np
from scipy.optimize import linprog
from .fair_common import defender_histories,TabularPolicy,canonical_table
from .fast_sim import pack_params
from .fast_solvers import nb_train_q_br_tier_b
from .fast_orlc import compile_policy_to_trie,OPP_TRIE,OPP_SCRIPT_MIX,OPP_SCRIPT_S1,extract_tabular_policy_from_tree,nb_eval_pair_crn_batch
from .storage20 import save_model

def solve_matrix(M):
    M=np.asarray(M,dtype=float)
    m,g=M.shape
    res=linprog(np.r_[np.zeros(m),1.],A_ub=np.c_[M.T,-np.ones(g)],b_ub=np.zeros(g),
        A_eq=np.array([np.r_[np.ones(m),0.]]),b_eq=[1.],bounds=[(0,None)]*m+[(None,None)],method='highs')
    if not res.success:
        raise RuntimeError(res.message)
    w=np.maximum(0.,res.x[:m])
    w=w/w.sum()
    assert abs(float((w@M).max())-float(res.fun))<1e-6
    return w,float(res.fun)

def behavioral(bank,weights):
    """Kuhn equivalence under perfect recall. Do not redraw experts independently at each step."""
    tables=[canonical_table(x).table for x in bank]
    p=TabularPolicy(5)
    keys=sorted(defender_histories(),key=len)
    reach={}
    for h in keys:
        pri=np.asarray(weights) if len(h)==1 else reach[h[:-2]][:,h[-2]]
        reach[h]=pri[:,None]*np.stack([d[h] for d in tables])
        w=reach[h].sum(axis=0)
        p.table[h]=w/w.sum() if w.sum()>0 else np.mean([d[h] for d in tables],axis=0)
    return p

def _trie(pol,n):
    t=compile_policy_to_trie(pol,n)
    return t.edge_start,t.edge_end,t.edge_key,t.edge_dst,t.root_obs_key,t.root_nid,t.probs,t.has_probs

def train_mix(cfg,n,seed,dst=None):
    if n%1400:
        raise ValueError('expected multiple of 1400')
    each=n*17//140
    per=n//280
    assert each*7+42*per==n
    arrays=pack_params(cfg)
    opp=_trie(None,cfg.num_attacker_actions)
    post,hp=np.zeros((2,2)),np.zeros(5)
    M=np.zeros((7,6))
    bank=[]
    for i,mode in enumerate([OPP_SCRIPT_S1+j for j in range(6)]+[OPP_SCRIPT_MIX]):
        h,pa,aa,pi,_=nb_train_q_br_tier_b(0,each,seed+7000000+i,*arrays,mode,*opp,.35,.05,100000,400000)
        policy=extract_tabular_policy_from_tree(h,pa,aa,pi,5)
        bank.append(policy)
        if dst is not None:
            save_model(dst.parent/'experts'/f'policy{i}.npz',policy,None,
                dict(mode=mode,seed=seed+7000000+i,used=each))
        tr=_trie(policy,5)
        for k in range(6):
            # CRN across experts. Independent panels for different columns.
            start=seed+7200000+k*per
            seeds=np.arange(start,start+per,dtype=np.int64)
            M[i,k]=nb_eval_pair_crn_batch(seeds,*arrays,OPP_TRIE,*tr,post,hp,OPP_SCRIPT_S1+k,*opp)[0].mean()
    w,z=solve_matrix(M)
    return behavioral(bank,w),behavioral(bank,np.ones(7)/7),dict(used=n,per_expert=each,per_cell=per,
        weights=w.tolist(),value=z,matrix=M.tolist(),realization_equivalent=True,first_panel_seed=seed+7200000)
