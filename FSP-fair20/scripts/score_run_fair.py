"""A separate evaluation search per condition, no reusing fits as evaluation data."""
import os,sys,time,argparse,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbtc_fsp.score_fair import *

def check_seal():
    a=read(LOCK)
    b=read(OUT/'dev'/'lock.json')
    assert a['previous']==hashfile(OUT/'dev'/'lock.json')
    for phase,seal in [('dev',b),('refined',a)]:
        label='tune' if phase=='dev' else 'refine'
        transform='cal' if phase=='dev' else 'refine'
        assert seal['source']==hashfile(HOME/'scripts'/f'{label}_fair.py')
        assert seal['transform']==hashfile(HOME/'cbtc_fsp'/f'{transform}_fair.py')
        assert set(seal['options'])==set(ALL)
        for name in ALL:
            f=OUT/phase/f'{name}.json'
            assert seal['files'][name]==hashfile(f) and read(f)['settings']==seal['options'][name]
    assert b['metric']==hashfile(HOME/'cbtc_fsp/metrics20.py')
    assert sum(len(choices(g)) for g in COMMON)<=MAX_ROWS
    return version()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('experiments',nargs='+',choices=['E2','E4'])
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--begin',type=int,default=0)
    p.add_argument('--end',type=int,default=20)
    p.add_argument('--wait',action='store_true')
    a=p.parse_args()
    assert 0<=a.begin<a.end<=20 and len(set(a.experiments))==len(a.experiments)
    if a.wait:
        while not LOCK.exists(): time.sleep(4)
    ver=check_seal()
    jobs=[(g,s,m) for g in a.experiments for s in range(a.begin,a.end) for m in choices(g)]
    assert len(set(jobs))==len(jobs)
    print(time.strftime('%H:%M:%S'),'START',len(jobs),a,ver,flush=True)
    pending=set(jobs)
    failed=[]
    while pending:
        ready=[]
        for g,s,m in jobs:
            if (g,s,m) not in pending: continue
            b=spec(m,read(LOCK))[0]
            required=list(COMMON[g])+([b] if b and b not in RULE_MODES else [])
            if all(fitted(g,s,x).with_suffix('.json').exists() for x in required):
                ready.append((g,s,m))
        if not ready:
            if not a.wait: raise RuntimeError(('missing fits',len(pending)))
            time.sleep(5)
            continue
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            future={pool.submit(evaluate,*job,ver):job for job in ready}
            for f in as_completed(future):
                job=future[f]
                try:
                    result=f.result()
                    print(time.strftime('%H:%M:%S'),result,flush=True)
                except BaseException:
                    failed.append(job)
                    print('FAILED',job,traceback.format_exc(),flush=True)
                    if len(failed)>=2:
                        for item in future: item.cancel()
                        raise
                pending.remove(job)
    if failed: raise RuntimeError(failed)
    print(time.strftime('%H:%M:%S'),'FINISHED',len(jobs),flush=True)
if __name__=='__main__':
    main()
