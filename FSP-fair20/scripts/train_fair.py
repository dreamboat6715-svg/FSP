"""Checkpointed independent fits. Total episodes count both players' training."""
import sys,os,time,argparse,traceback
from pathlib import Path
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor,as_completed
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[var]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbtc_fsp.fair_spec import *
from cbtc_fsp.config import canonical_config
from cbtc_fsp import fast_solvers as fs
import numpy as np

def fit(g,s,m):
    t=time.monotonic()
    dst=fitted(g,s,m)
    files=train_sources(m)
    code=digest(files)
    n=BUDGET[g][0]
    seed=seed_for(g,s)
    if dst.with_suffix('.json').exists():
        row=read(dst.with_suffix('.json'))
        if row['code']!=code or row['used']!=n or row['seed']!=seed or row['sha256']!=hashfile(dst):
            raise ValueError('incompatible fit '+str(dst))
        return 'cached',g,s,m
    cfg=canonical_config()
    a=None
    info={'used':n}
    if m=='FSP' or g=='E4':
        kw=dict(total_budget=n,delta_tr=.05,seed=seed,max_rounds=24,n_0=2500,eta_0=.18,
            B_SL=2000,reward_range=(.75,1.),zero_det_radius=True,full_budget=True)
        kw.update(ABL.get(m,{}))
        res=fs.run_fast_certified_fsp(cfg,fs.FastCFSPConfig(**kw))
        d,a=res.output_policy_D,res.output_policy_A
        cp=[asdict(c) for c in res.checkpoints]
        va,vd=res.v_hi_A_min,res.v_hi_D_min
        if m=='LastEval':
            d,a=res.last_evaluated_D,res.last_evaluated_A
            va,vd=cp[-1]['v_hi_A'],cp[-1]['v_hi_D']
        info=dict(used=res.total_episodes,rounds=res.rounds_completed,stop=res.stop_reason,config=kw,
            B=max(0.,va+vd-1.),raw_vhi_A=va,raw_vhi_D=vd,checkpoints=cp)
        assert len(cp)>0 and va+vd>=1.-1e-10
    elif m=='Mixed_Q':
        d=fs.run_fast_B4b_dr_rl(cfg,n,seed=seed)
    elif m=='Nominal_Q':
        d=fs.run_fast_B4a_nominal_rl(cfg,n,seed=seed)
    elif m=='OS_MCCFR':
        d,a=fs.run_fast_B6_osmccfr(cfg,n,seed=seed)
        info.update(clipped_regrets=False)
    elif m=='Visit_FSP':
        d,a=fs.run_fast_B5_vanilla_fsp(cfg,n,n_rounds=22,seed=seed)
    elif m in ('Posterior','OneStep'):
        from cbtc_fsp.rulefair import train_rule
        d,a,info=train_rule(cfg,m,n,seed)
    elif m in ('Adaptive_FTRL','FSP_FQI'):
        from cbtc_fsp.gamefair import train_game
        d,a,info=train_game(cfg,m,n,seed)
    elif m in ('NFSP','PPO'):
        from cbtc_fsp.neuralfair import train_neural
        d,a,info=train_neural(cfg,m,n,seed)
    elif m=='Minimax':
        from cbtc_fsp.mixfair import train_mix
        d,e,info=train_mix(cfg,n,seed,dst)
        save_model(fitted(g,s,'EqualMix'),e,None,dict(used=n,budget=n,seed=seed,code=code,sources=files,method='EqualMix',paired='Minimax'))
    else:
        raise ValueError(m)
    assert info['used']==n and d.n_actions==5 and (a is None or a.n_actions==9)
    assert digest(files)==code
    for p in (d,a):
        if p is None or not p.table: continue
        v=np.stack(list(p.table.values()))
        assert np.isfinite(v).all() and np.min(v)>=-1e-9 and np.allclose(v.sum(1),1.,atol=1e-6)
    info.update(seed=seed,method=m,group=g,index=s,budget=n,code=code,sources=files,elapsed=time.monotonic()-t)
    save_model(dst,d,a,info)
    assert len(load_model(dst).table)==len(d.table)
    return 'done',g,s,m,info['used'],len(d.table),round(time.monotonic()-t,1)
def batch_args(phase):
    if phase=='basic': return [('dev',s,m) for s in range(3) for m in ('FSP','Mixed_Q','OS_MCCFR')]+[('E2',s,m) for s in range(20) for m in BASIC]
    if phase=='E4': return [('E4',s,m) for s in range(20) for m in ABL]
    methods={'rules':('Posterior','OneStep'),'game':('FSP_FQI','Adaptive_FTRL'),'neural':('PPO','NFSP'),'mix':('Minimax',)}[phase]
    return [('dev',s,m) for s in range(3) for m in methods if m in DEVS]+[('E2',s,m) for s in range(20) for m in methods]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phases',nargs='+')
    p.add_argument('--workers',type=int,default=6)
    args=p.parse_args()
    tasks=[job for name in args.phases for job in batch_args(name)]
    assert len(tasks)==len(set(tasks))
    errors=[]
    print(time.strftime('%H:%M:%S'),'started',args,len(tasks),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fsmap={pool.submit(fit,*job):job for job in tasks}
        for f in as_completed(fsmap):
            try:
                print(time.strftime('%H:%M:%S'),f.result(),flush=True)
            except Exception:
                print('FAILED',fsmap[f],traceback.format_exc(),flush=True)
                errors.append(fsmap[f])
                if len(errors)>=3:
                    for item in fsmap: item.cancel()
                    raise
    if errors: raise RuntimeError(errors)
    print(time.strftime('%H:%M:%S'),'FINISHED',len(tasks),flush=True)
