"""Fit the original rule parameters on validation-only episodes and estimate the paired baseline."""
from pathlib import Path
import sys, time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbtc_fsp.storage20 import *
from cbtc_fsp.config import canonical_config
from cbtc_fsp.paper_experiments import fit_bayesian_posterior_table,tune_heuristics_on_validation,estimate_j0_fast

if __name__=='__main__':
    cfg=canonical_config()
    start=time.monotonic()
    post=fit_bayesian_posterior_table(cfg,n_episodes=6000,seed=1234)
    print('posterior',post, time.monotonic()-start,flush=True)
    hp=tune_heuristics_on_validation(cfg,post,val_episodes=2000,seed_start=600000)
    # Evaluation error is split across the baseline, all upper bounds, and all candidate lower bounds.
    j0,jlo=estimate_j0_fast(cfg,n_episodes=100000,delta=.01,reward_range=(.75,1.),seed_start=900000000)
    put(ROOT/'calibration.json',dict(post=post.tolist(),hp=hp.tolist(),j0=j0,jlo=jlo,
        post_count=6000,rule_calibration=2000,reference_count=100000,reference_delta=.01))
    print('finished',hp,j0,jlo,time.monotonic()-start,flush=True)
