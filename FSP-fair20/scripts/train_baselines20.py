"""Stage 1. Train the four original learning comparators for all 20 independent seeds."""
import sys, os, time, hashlib, inspect, argparse, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
for var in ('NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbtc_fsp.storage20 import *
from cbtc_fsp.fast_solvers import run_fast_B4a_nominal_rl,run_fast_B4b_dr_rl,run_fast_B5_vanilla_fsp,run_fast_B6_osmccfr
from cbtc_fsp.config import canonical_config

def signature():
    base = ROOT.parents[1]/'cbtc_fsp'
    code = get(base/'fast_solvers.py').split('def nb_train_q_br_tier_b')[-1]
    src = get(base/'fast_orlc.py').split('def _nb_weissman_rad')[0]
    return hashlib.sha256((code+src+get(base/'fast_sim.py')+get(base/'config.py')+get(base/'observations.py')).encode()).hexdigest()

def task(s,m):
    start=time.monotonic()
    path=model_path('E2',s,m)
    seed=group_seed('E2',s)
    budget=BUDGET['E2'][0]
    version=signature()
    if path.exists() and path.with_suffix('.json').exists():
        info=read(path.with_suffix('.json'))
        if info['code']==version and info['budget']==budget and info['seed']==seed and hashfile(path)==info['sha256']:
            return 'resume',s,m
        raise RuntimeError('mismatched cache '+str(path))
    cfg=canonical_config()
    a=None
    if m==E2_BASE[0]:
        d=run_fast_B4a_nominal_rl(cfg,budget,seed=seed)
    elif m==E2_BASE[1]:
        d=run_fast_B4b_dr_rl(cfg,budget,seed=seed)
    elif m==E2_BASE[2]:
        d,a=run_fast_B5_vanilla_fsp(cfg,budget,n_rounds=22,seed=seed)
    else:
        assert m==E2_BASE[3]
        d,a=run_fast_B6_osmccfr(cfg,budget,seed=seed)
    save_model(path,d,a,dict(code=version,budget=budget,seed=seed,method=m,seconds=time.monotonic()-start))
    assert len(load_model(path).table)==len(d.table)
    return 'done',s,m,len(d.table),round(time.monotonic()-start,1)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs=[pool.submit(task,s,m) for s in range(20) for m in E2_BASE]
        for f in as_completed(futs):
            print(time.strftime('%H:%M:%S'),f.result(),flush=True)
