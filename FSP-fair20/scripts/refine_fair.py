"""Prespecified second-stage validation. No formal reports are read."""
from tune_fair import *
from cbtc_fsp.refine_fair import extended_grid,apply_refine

def refine(m):
    src=OUT/'dev'/f'{m}.json'
    dst=OUT/'refined'/f'{m}.json'
    while not src.exists(): time.sleep(3)
    earlier=read(src)
    code=digest(['scripts/refine_fair.py','cbtc_fsp/refine_fair.py','scripts/tune_fair.py','cbtc_fsp/cal_fair.py'])
    if dst.exists():
        assert read(dst)['previous']==hashfile(src) and read(dst)['code']==code
        return 'cached',m
    cfg=canonical_config()
    raw=[canonical_table(load_model(fitted('dev',s,m)),False) for s in range(3)]
    data=[[inputs(x,fill) for x in raw] for fill in (False,True)]
    tests=0
    def stage(i,choices,reps,n):
        nonlocal tests
        scores=[]
        for opt in choices:
            group=[]
            for j in range(reps):
                start=540000000+1000000*i+100000*j
                pol=raw[j] if opt is None else apply_refine(data[int(opt.get('fill',False))][j],opt)
                d=evaluate_fixed(cfg,OPP_TRIE,pol,np.zeros((2,2)),np.zeros(5),np.arange(start,start+n))
                group.append({k:d[k] for k in FIELDS})
                tests+=7*n
            mean={k:float(np.mean([v[k] for v in group])) for k in FIELDS}
            scores.append(dict(opt=opt,mean=mean,cost=value(mean),scores=group))
        return sorted(scores,key=rank)
    best=earlier['settings']
    start=stage(1,[best]+list(extended_grid()),1,2500)
    finalists=[best]+[r['opt'] for r in start if r['opt']!=best][:6]
    verify=stage(2,finalists,3,12000)
    assert len(start)==57 and len(verify)==7
    options=[r for r in verify if r['mean']['FPR']<=.005]
    chosen=(options or verify)[0]
    put(dst,dict(method=m,previous=hashfile(src),code=code,episodes=tests,stage=start,
        final=verify,feasible=bool(options),chosen=chosen,settings=chosen['opt']))
    return 'done',m,tests,round(chosen['cost'],6)
def main2():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(refine,m) for m in ALGOS]):
            print(time.strftime('%H:%M:%S'),f.result(),flush=True)
    files={m:hashfile(OUT/'refined'/f'{m}.json') for m in ALGOS}
    opts={m:read(OUT/'refined'/f'{m}.json')['settings'] for m in ALGOS}
    assert opts['FSP'] is not None
    lock=OUT/'refined'/'lock.json'
    seal=dict(files=files,options=opts,transform=hashfile(HOME/'cbtc_fsp/refine_fair.py'),
         previous=hashfile(OUT/'dev'/'lock.json'),source=hashfile(HOME/'scripts/refine_fair.py'))
    if lock.exists(): assert read(lock)==seal
    else: put(lock,seal)
    print('LOCKED',hashfile(lock),flush=True)
if __name__=='__main__':
    main2()
