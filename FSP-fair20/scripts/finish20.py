"""Two experiments, checkpointed per method, with one final frozen deployment rule."""
import os, sys, time, argparse, traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
for var in ('NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train_fsp20 import train, signature as fsp_signature
from train_baselines20 import signature as base_signature
from cbtc_fsp.storage20 import *
from cbtc_fsp.evaluation20 import eval_row,version,sources,UPPER_ALPHA,LOWER_ALPHA

def do(task):
    g,s,m,v=task
    if g=='E4':
        res=train(g,s,m)
        print(time.strftime('%H:%M:%S'), 'fit',res,flush=True)
    return eval_row(g,s,m,v)

def ready(g,s):
    return all((ROOT/'records'/g/f'{s:02d}'/(m+'.json')).is_file() for m in METHODS[g])

def merge(g,s,v):
    d=ROOT/'records'/g/f'{s:02d}'
    reports={m:read(d/(m+'.json')) for m in METHODS[g]}
    b,o,n=BUDGET[g]
    for m,row in reports.items():
        assert row['version']==v and row['method']==m and row['seed_index']==s
        assert row['orlc_used']==o and row['crn_per_scenario']==n
        assert row['train_used']==(0 if m in RULES else b)
        if m not in RULES:
            path=model_path(g,s,m)
            fit=read(path.with_suffix('.json'))
            assert fit['seed']==group_seed(g,s) and fit['budget']==b
            assert fit['code']==(base_signature() if m in E2_BASE else fsp_signature())
            assert fit['sha256']==row['dependencies'][m]==hashfile(path)
        assert row['counts']['episodes']==n*6 and row['counts']['events']==n*9
        assert row['counts']['eligible_events']==n*8
        assert row['counts']['tn']+row['counts']['fp']==n*24
    put(ROOT/g/f'seed_{s:02d}.json',dict(version=v,seed=s,complete=True,reports=reports))
    print(time.strftime('%H:%M:%S'),'SEALED',g,s,flush=True)

def check_seed(s):
    return all(model_path('E2',s,m).with_suffix('.json').is_file() for m in METHODS['E2'] if m not in RULES)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=7)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--stop',type=int,default=20)
    p.add_argument('--group',choices=['E2','E4','both'],default='both')
    p.add_argument('--audit-only',action='store_true')
    p.add_argument('--wait-fits',action='store_true')
    args=p.parse_args()
    assert 0<=args.start<args.stop<=20
    chosen=read(ROOT/'dev/chosen.json')
    assert chosen['defense_source']==hashfile(ROOT.parents[1]/'cbtc_fsp/defense20.py')
    v=version()
    manifest=ROOT/'manifest.json'
    meta=dict(version=v,training_seeds={g:[group_seed(g,s) for s in range(20)] for g in METHODS},
              files=sources(),budgets=BUDGET,methods=METHODS,upper_alpha=UPPER_ALPHA,lower_alpha=LOWER_ALPHA,
              calibration=chosen['settings'])
    if manifest.exists() and read(manifest)['version']!=v:
        raise ValueError("New version requires a clean run directory")
    put(manifest,meta)
    groups=('E2','E4') if args.group=='both' else (args.group,)
    seeds=range(args.start,args.stop)
    if args.audit_only:
        for s in seeds:
            for g in groups:
                merge(g,s,v)
        return
    errors=[]
    print(time.strftime('%H:%M:%S'),v,args,flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks={}
        for s in seeds:
            for g in groups:
                if g=='E2' and not check_seed(s):
                    if not args.wait_fits:
                        raise RuntimeError(f'Pending E2 fit {s}')
                    for _ in range(360):
                        if check_seed(s): break
                        time.sleep(5)
                    if not check_seed(s):
                        raise RuntimeError(f'Pending E2 fit {s}')
                for m in METHODS[g]:
                    task=g,s,m,v
                    tasks[pool.submit(do,task)]=task
        complete={}
        for f in as_completed(tasks):
            g,s,m,_=tasks[f]
            try:
                print(time.strftime('%H:%M:%S'),f.result(),flush=True)
                complete[g,s]=complete.get((g,s),0)+1
                if complete[g,s]==len(METHODS[g]):
                    merge(g,s,v)
            except Exception:
                print('FAILED',g,s,m,traceback.format_exc(),flush=True)
                errors.append((g,s,m))
                if len(errors)>=3:
                    for ff in tasks:
                        ff.cancel()
                    raise
    if errors:
        raise RuntimeError(errors)
    print('FINISHED',groups,len(seeds),v,flush=True)

if __name__=='__main__':
    main()
