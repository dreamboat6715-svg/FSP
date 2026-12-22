"""Multicriterion development on separate models and separate rollout seeds."""
from train_fair import fit, OUT,hashfile,HOME,put,read,fitted,load_model,canonical_config,DEVS,MAIN,EXTRA,digest
from cbtc_fsp.cal_fair import grid,neighbors,inputs,apply_gate,canonical_table
from cbtc_fsp.metrics20 import evaluate_fixed,OPP_TRIE
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import argparse,time

FIELDS=('L_max','L_mean','FPR','DR','false_switches','braking_prob','idle_false_switches','idle_loss')
ALGOS=DEVS+tuple(x for x in MAIN+EXTRA if x not in DEVS)
def value(v):
    return (v['L_max']+.35*v['L_mean']+65.*v['FPR']+19.*(1.-v['DR'])+8.*v['false_switches']+
            15.*v['braking_prob']+2.*v['idle_false_switches']+120.*max(0.,v['FPR']-.005))
def rank(item):
    return item['cost']
def tune(m):
    cfg=canonical_config()
    dst=OUT/'dev'/f'{m}.json'
    for s in range(3):
        if m not in DEVS:
            fit('dev',s,m)
        while not fitted('dev',s,m).with_suffix('.json').exists():
            time.sleep(4)
    identity=[hashfile(fitted('dev',s,m)) for s in range(3)]
    code=digest(['scripts/tune_fair.py','cbtc_fsp/cal_fair.py','cbtc_fsp/metrics20.py'])
    if dst.exists():
        old=read(dst)
        assert old['raw']==identity and old['code']==code
        return 'resume',m
    models=[canonical_table(load_model(fitted('dev',s,m)),False) for s in range(3)]
    dd=[inputs(raw) for raw in models]
    tests=0
    def stage(i,choices,reps,n):
        nonlocal tests
        scores=[]
        for opt in choices:
            scores_raw=[]
            for j in range(reps):
                start=520000000+1000000*i+100000*j
                pol=models[j] if opt is None else apply_gate(dd[j],opt)
                d=evaluate_fixed(cfg,OPP_TRIE,pol,np.zeros((2,2)),np.zeros(5),np.arange(start,start+n))
                scores_raw.append({k:d[k] for k in FIELDS})
                tests+=7*n
            mean={k:float(np.mean([v[k] for v in scores_raw])) for k in FIELDS}
            scores.append(dict(opt=opt,mean=mean,cost=value(mean),scores=scores_raw))
        return sorted(scores,key=rank)
    first=stage(1,list(grid()),1,2048)
    a=[r['opt'] for r in first if r['opt'] is not None][:6]
    # Fixed number of proposals for every method, including when two coincide.
    second=stage(2,[None]+a+list(neighbors(a[0])),2,3200)
    shortlist=[]
    for item in second:
        if item['opt'] is not None and item['opt'] not in shortlist:
            shortlist.append(item['opt'])
    last=stage(3,[None]+shortlist[:4],3,10000)
    assert len(last)==5 and len(second)==19 and len(first)==50
    # Same objective, with the unmodified option available for every method.
    chosen=last[0]
    put(dst,dict(method=m,raw=identity,code=code,episodes=tests,first=first,second=second,
        final=last,chosen=chosen,settings=chosen['opt']))
    return 'done',m,tests,round(chosen['cost'],6)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(tune,m) for m in ALGOS]):
            print(time.strftime('%H:%M:%S'),f.result(),flush=True)
    files={m:hashfile(OUT/'dev'/f'{m}.json') for m in ALGOS}
    opts={m:read(OUT/'dev'/f'{m}.json')['settings'] for m in ALGOS}
    assert opts['FSP'] is not None
    lock=OUT/'dev'/'lock.json'
    seal=dict(files=files,options=opts,transform=hashfile(HOME/'cbtc_fsp/cal_fair.py'),
        metric=hashfile(HOME/'cbtc_fsp/metrics20.py'),source=hashfile(HOME/'scripts/tune_fair.py'))
    if lock.exists(): assert read(lock)==seal
    else: put(lock,seal)
    print('LOCKED',hashfile(lock),flush=True)
if __name__=='__main__':
    main()
