"""Original E4 supplementary analyses, repeated at the complete budgets on 20 seeds."""
import os,sys,time,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
for var in ('NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbtc_fsp.storage20 import ROOT,read,put,save_model,hashfile,load_model
from cbtc_fsp.certified_fsp import run_certified_fsp,CertifiedFSPConfig
from cbtc_fsp.orlc import TierAAdapter
from cbtc_fsp.tier_a import TierAConfig,TierAGame
from cbtc_fsp.evaluation20 import trie,version,regularize,canonical_config,OPP_TRIE,nb_run_orlc_tier_b,pack_params
from cbtc_fsp.fast_solvers import run_fast_certified_fsp,FastCFSPConfig
import numpy as np

from cbtc_fsp.fair_spec import OUT,digest,train_sources
folder=OUT/'supplement'
namesA={'Full_Alg1':{},'A1_GlobalBound':{'ablation_A1_global_bonus':True},
 'A2_DefaultSupport':{'ablation_A2_default_d_sw':True},'A3_BiasedAveraging':{'ablation_A3_reuse_search_traj':True},
 'A4a_LastRound':{'ablation_A4_output_last':True},'A4b_NoRoundCap':{'ablation_A5_no_round_cap':True}}
namesB={'Full_Alg1':(0,0,.75,1),'A1_GlobalBound':(1,0,.75,1),'A2_DefaultSupport':(0,1,.75,1),
        'OrigRange_0_1':(0,0,0.,0),'Wide':(0,0,0.,1),'NoZero':(0,0,.75,0)}
game=None
def identity():
    pkg=ROOT.parents[1]/'cbtc_fsp'
    return digest(train_sources('FSP')+['cbtc_fsp/'+m+'.py' for m in ('orlc','certified_fsp','tier_a')]+['scripts/supplement20.py','results/run20/calibration.json'])

def tier_a(s):
    global game
    if game is None:
        game=TierAGame.build_from_tier_b(TierAConfig(T=3))
    val=game.solve_exact_nash().value
    adapter=TierAAdapter(game)
    out={}
    seed=510000000+997*s
    for label,kw in namesA.items():
        cfg=CertifiedFSPConfig(total_budget=100000,delta_tr=.05,max_rounds=14,round_cap_base=3500,
            eta_0=-1.,avg_samples_per_round=250,reward_range=(.75,1.),zero_det_radius=True,seed=seed,**kw)
        model=run_certified_fsp(adapter,cfg,keep_checkpoint_policies=True)
        assert model.total_episodes==100000,model.total_episodes
        va=game.exact_best_response_A(model.output_policy_D)[0]
        vd=game.exact_best_response_D(model.output_policy_A)[0]
        errors=[]
        for r in model.checkpoints:
            ca=game.exact_best_response_A(r.sigma_D_eval)[0]
            cd=1.-game.exact_best_response_D(r.sigma_A_eval)[0]
            la=game.exact_value(r.sigma_D_eval,r.br_A_policy)
            ld=1.-game.exact_value(r.br_D_policy,r.sigma_A_eval)
            errors.append(max(ca-r.v_hi_A,cd-r.v_hi_D,r.v_lo_A-la,r.v_lo_D-ld))
        out[label]=dict(B=model.B_out_norm,W=va,exact_gap=va-val,exact_two_sided=va-vd,
               rounds=len(errors),budget=model.total_episodes,
               violated=bool(max(errors)>1e-9 or va-vd>model.B_out_norm+1e-9),
               max_round_excess=float(max(errors)))
    return dict(seed=seed,results=out,nash=float(val))
def tier_b(s):
    cfg=canonical_config()
    seed=512000000+997*s
    cal=read(ROOT/'calibration.json')
    settings=None
    res=run_fast_certified_fsp(cfg,FastCFSPConfig(total_budget=600000,delta_tr=.05,
        max_rounds=16,n_0=2500,eta_0=.18,B_SL=2000,reward_range=(.75,1.),zero_det_radius=True,
        seed=seed,full_budget=True))
    assert res.total_episodes==600000
    pol=regularize(res.output_policy_D,settings)
    dst=folder/f'model_{s:02d}.npz'
    save_model(dst,pol,None,dict(seed=seed,settings=settings))
    tr=trie(load_model(dst),cfg.num_defender_actions)
    out={}
    for name,(g,d,r,z) in namesB.items():
        result=nb_run_orlc_tier_b(1,1200000,.04/120,-1.,515000000+1999*s,*pack_params(cfg),
             OPP_TRIE,*tr,np.asarray(cal['post']),np.asarray(cal['hp']),g,d,50000,cfg.default_support_bounds()[1],
             r,1.,z,100000,400000)
        upper=float(result[6])
        assert result[7]==1200000
        out[name]=dict(v_hi_A=upper,W_hi=cfg.J_max*upper-cal['jlo'],nodes=int(result[9]),budget=int(result[7]))
    return dict(seed=seed,train=res.total_episodes,policy_sha256=hashfile(dst),results=out)
def job(t,s):
    path=folder/t/f'seed_{s:02d}.json'
    code=identity()
    start=time.monotonic()
    if path.exists():
        assert read(path)['code']==code
        return 'resume',t,s
    data=(tier_a if t=='TierA' else tier_b)(s)
    data.update(code=code,seconds=time.monotonic()-start)
    put(path,data)
    return 'done',t,s,round(data['seconds'],1)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(job,t,s) for s in range(20) for t in ('TierA','TierB')]
        try:
            for f in as_completed(jobs):
                print(time.strftime('%H:%M:%S'),f.result(),flush=True)
        except BaseException:
            for candidate in jobs:
                candidate.cancel()
            raise
    print('FINISHED supplementary E4',flush=True)
