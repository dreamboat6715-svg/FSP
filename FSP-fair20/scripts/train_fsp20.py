"""Full-size FSP fits with per-policy provenance. Hold out validation seeds from E2 and E4."""
import sys, os, time, argparse, traceback, ctypes
from dataclasses import asdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
for var in ('NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbtc_fsp.storage20 import *
from cbtc_fsp.config import canonical_config
from cbtc_fsp.fast_solvers import FastCFSPConfig,run_fast_certified_fsp

def signature():
    base=ROOT.parents[1]/'cbtc_fsp'
    return hashlib.sha256(''.join(hashfile(base/(f+'.py')) for f in
        ('config','fast_sim','fast_orlc','observations','fast_solvers')).encode()).hexdigest()

def train(g,s,m):
    t=time.monotonic()
    path=model_path(g,s,m)
    code=signature()
    seed=group_seed(g,s) if g!='dev' else 200000+s*1039
    budget=BUDGET['E4' if g=='E4' else 'E2'][0]
    kw=dict(total_budget=budget,delta_tr=.05,seed=seed,max_rounds=24,n_0=2500,eta_0=.18,
            B_SL=2000,reward_range=(.75,1.),zero_det_radius=True,full_budget=True)
    kw.update(AB.get(m,{}))
    if path.exists() and path.with_suffix('.json').exists():
        meta=read(path.with_suffix('.json'))
        if meta['code']==code and meta['config']==json.loads(json.dumps(kw)) and hashfile(path)==meta['sha256']:
            return 'resume',g,s,m
        raise RuntimeError('wrong fit cache '+str(path))
    res=run_fast_certified_fsp(canonical_config(),FastCFSPConfig(**kw))
    assert res.total_episodes == budget and res.rounds_completed
    info=dict(code=code,method=m,seed=seed,budget=budget,used=res.total_episodes,
              rounds=res.rounds_completed,stop=res.stop_reason,config=kw,
              raw_B=res.B_out_norm,raw_vhi_A=res.v_hi_A_min,raw_vhi_D=res.v_hi_D_min,
              checkpoints=[asdict(cp) for cp in res.checkpoints],seconds=time.monotonic()-t)
    save_model(path,res.output_policy_D,res.output_policy_A,info)
    assert len(load_model(path).table)==len(res.output_policy_D.table)
    return 'done',g,s,m,res.total_episodes,res.rounds_completed,round(time.monotonic()-t,1)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=7)
    parser.add_argument('--stage',choices=['first','rest','all'],default='all')
    args=parser.parse_args()
    first=[('dev',s,'Certified_FSP') for s in range(3)]+[('E2',s,'Certified_FSP') for s in range(20)]
    rest=[('E4',s,m) for s in range(20) for m in AB]
    tasks=first if args.stage=='first' else rest if args.stage=='rest' else first+rest
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs={pool.submit(train,*q):q for q in tasks}
        errors=[]
        for f in as_completed(fs):
            try:
                print(time.strftime('%H:%M:%S'),f.result(),flush=True)
            except Exception:
                print('FAIL',fs[f],traceback.format_exc(),flush=True)
                errors.append(fs[f])
                if len(errors)>=3 and not any((ROOT/'models'/'E4').glob('*/*.json')):
                    for ff in fs:
                        ff.cancel()
                    raise
        if errors:
            raise RuntimeError(str(errors))

if __name__=='__main__':
    main()
