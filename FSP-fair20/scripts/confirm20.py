"""Final evaluation, after the extra validation. The model fits remain fixed.
Re-evaluate each changed deployment at its full budget. Unchanged B0-B6 rows are
exactly the previous evaluations, referenced with their original data hashes.
"""
import os,sys,time,hashlib,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[v]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gates20 import deploy
from cbtc_fsp.storage20 import ROOT,read,put,hashfile,model_path,save_model,load_model,METHODS,BUDGET,group_seed
from cbtc_fsp.observations import TabularPolicy
from cbtc_fsp.evaluation20 import (np,version,UPPER_ALPHA,LOWER_ALPHA,JSPAN,OPP_TRIE,canonical_config,
    trie,test_seeds,pack_params,nb_run_orlc_tier_b,extract_tabular_policy_from_tree,nb_eval_pair_crn_batch,
    lower_bound,evaluate_fixed)
from train_fsp20 import signature
FINAL=ROOT/'final'
KEYS=('L_max','L_mean','FPR','DR','false_switches','braking_prob','idle_false_switches','idle_loss')
def locked():
    meta=read(ROOT/'dev/locked.json')
    here=Path(__file__).parent
    for k,p in [('transform',here/'challenger20.py'),('source',here/'gates20.py'),
                ('base',ROOT/'dev/chosen.json'),('challenge',ROOT/'dev/challenge_choice.json')]:
        assert hashfile(p)==meta[k],str(p)
    return meta['settings']
def stamp():
    assert version()==read(ROOT/'manifest.json')['version']
    return hashlib.sha256((version()+hashfile(ROOT/'dev/locked.json')+hashfile(Path(__file__))).encode()).hexdigest()
def directory(g,m):
    return FINAL if g=='E4' or m=='Certified_FSP' else ROOT
def fit(g,s,m):
    path=model_path(g,s,m)
    meta=read(path.with_suffix('.json'))
    assert meta['used']==BUDGET[g][0] and meta['code']==signature() and meta['seed']==group_seed(g,s)
    return load_model(path),meta['sha256']
def assess(g,s,m,v):
    if stamp()!=v:
        raise RuntimeError('Source files changed after lock')
    t=time.monotonic()
    raw,fit_sha=fit(g,s,m)
    settings=locked()
    cfg=canonical_config()
    b,o,n=BUDGET[g]
    seeds=test_seeds(g,s,n)
    folder=FINAL/'records'/g/f'{s:02d}'
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/f'{m}.json'
    log=folder/f'{m}.npz'
    checkpoint=FINAL/'frozen'/g/f'{s:02d}'/f'{m}.npz'
    dep={m:fit_sha}
    opponents=[('CFSP_A','Certified_FSP'),('B5_A','B5_VanFSP'),('B6_A','B6_OSMCCFR')] if g=='E2' else [('A_tr',m)]
    dep.update({k:hashfile(model_path(g,s,k)) for _,k in opponents})
    if path.exists():
        old=read(path)
        assert old['version']==v and old['dependencies']==dep
        assert old['event_log_sha256']==hashfile(log) and old['policy_sha256']==hashfile(checkpoint)
        return 'resume',g,s,m
    policy=deploy(raw,settings)
    save_model(checkpoint,policy,None,dict(raw_sha=fit_sha,algorithm=m,settings=settings,version=v))
    policy=load_model(checkpoint)
    cal=read(ROOT/'calibration.json')
    post,hp=np.asarray(cal['post']),np.asarray(cal['hp'])
    args=(cfg,OPP_TRIE)
    row=evaluate_fixed(*args,policy,post,hp,seeds,log)
    def diagnostics(p):
        r=evaluate_fixed(*args,p,post,hp,seeds)
        return {k:r[k] for k in KEYS}
    row['before_calibration']=diagnostics(raw)
    if m in ('Certified_FSP','Full_Alg1'):
        neutral=TabularPolicy(5,{h:np.full(5,.2) for h in raw.table})
        row['uniform_instead_of_learned']=diagnostics(deploy(neutral,settings))
    arrays=pack_params(cfg)
    tr=trie(policy,cfg.num_defender_actions)
    rseed=(501000000 if g=='E2' else 601000000)+s
    result=nb_run_orlc_tier_b(1,o,UPPER_ALPHA,-1.,rseed,*arrays,OPP_TRIE,*tr,post,hp,
                               0,0,50000,1000,.75,1.,1,100000,400000)
    obs,par,pa,act,_,_,vhi,used,_,nodes,sup=result
    assert used==o
    br=extract_tabular_policy_from_tree(obs,par,pa,act,cfg.num_attacker_actions)
    values={k:r['loss'] for k,r in row['scenarios'].items() if k!='Idle'}
    diagnostics_by_policy={}
    for label,other in [('ORLC_BR',br)]+[(p,load_model(model_path(g,s,k),'A')) for p,k in opponents]:
        assert other is not None
        dj,brk,d2,d3,sw,rej,fb=nb_eval_pair_crn_batch(seeds,*arrays,OPP_TRIE,*tr,post,hp,OPP_TRIE,
                                                      *trie(other,cfg.num_attacker_actions))
        assert np.abs(dj).max()<=JSPAN+1e-8
        values[label]=float(dj.mean())
        diagnostics_by_policy[label]=dict(braking_prob=float(brk.mean()),false_switches=float(sw.mean()),
            cooldown_rejections=float(rej.mean()),loss_sd=float(dj.std(ddof=1)))
    assert len(values)==(10 if g=='E2' else 8)
    sel=max(values,key=values.get)
    own=values['CFSP_A' if g=='E2' else 'A_tr']
    lo=lower_bound(values[sel],n)
    hi=min(cfg.J_max*vhi-cal['jlo'],cfg.J_max-cal['jlo'])
    meta=read(model_path(g,s,m).with_suffix('.json'))
    row.update(version=v,method=m,seed_index=s,policy_sha256=hashfile(checkpoint),
        dependencies=dep,event_log_sha256=hashfile(log),eval_seed_start=int(seeds[0]),
        orlc_seed=rseed,train_used=b,orlc_used=int(used),crn_per_scenario=n,orlc_nodes=int(nodes),
        support_max=int(sup),candidate_means=values,adaptive_diagnostics=diagnostics_by_policy,
        strongest_candidate=sel,W_mean=values[sel],W_lo=lo,W_hi=hi,self_eval_dJ=own,
        delta_under=lo-own,mean_minus_self=values[sel]-own,lower_alpha=LOWER_ALPHA,upper_alpha=UPPER_ALPHA,
        interval_inverted=lo>hi+1e-8,raw_training_B=meta['raw_B'],raw_training_rounds=meta['rounds'],
        seconds=time.monotonic()-t)
    put(path,row)
    return 'done',g,s,m,int(used),round(time.monotonic()-t,2)
def merge(g,s,v):
    reports={}
    for m in METHODS[g]:
        root=directory(g,m)
        folder=root/'records'/g/f'{s:02d}'
        r=read(folder/f'{m}.json')
        assert r['seed_index']==s and r['method']==m
        assert r['version']==(v if root==FINAL else version())
        assert r['event_log_sha256']==hashfile(folder/f'{m}.npz')
        assert r['orlc_used']==BUDGET[g][1] and r['crn_per_scenario']==BUDGET[g][2]
        if r['train_used']:
            assert r['train_used']==BUDGET[g][0]
            assert hashfile(root/'frozen'/g/f'{s:02d}'/f'{m}.npz')==r['policy_sha256']
        r['record_directory']='final' if root==FINAL else 'original'
        reports[m]=r
    put(FINAL/g/f'seed_{s:02d}.json',dict(version=v,seed=s,complete=True,reports=reports))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--merge-only',action='store_true')
    parser.add_argument('--stream',action='store_true',help='Wait for the full fits being produced by finish20.')
    args=parser.parse_args()
    v=stamp()
    put(FINAL/'manifest.json',dict(version=v,base_version=version(),settings=locked(),
        source=hashfile(Path(__file__)),lock=hashfile(ROOT/'dev/locked.json'),budgets=BUDGET,
        unchanged_E2=METHODS['E2'][1:],upper_alpha=UPPER_ALPHA,lower_alpha=LOWER_ALPHA))
    if not args.merge_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            work=[(g,s,m) for s in range(20) for g in METHODS for m in METHODS[g] if directory(g,m)==FINAL]
            running={}
            deadline=time.monotonic()+12000
            try:
                while running or work:
                    for f in list(running):
                        if f.done():
                            print(time.strftime('%H:%M:%S'),f.result(),flush=True)
                            del running[f]
                    for task in work[:]:
                        if len(running)>=args.workers*2:
                            break
                        if not model_path(*task).with_suffix('.json').exists():
                            if args.stream and time.monotonic()<deadline:
                                continue
                            raise FileNotFoundError(str(model_path(*task)))
                        running[pool.submit(assess,*task,v)]=task
                        work.remove(task)
                    if running or work:
                        time.sleep(1.5)
            except BaseException:
                for f in running:
                    f.cancel()
                raise
    for s in range(20):
        for g in METHODS:
            merge(g,s,v)
    print('SEALED 20 final E2 and E4',v,flush=True)
if __name__=='__main__':
    main()
