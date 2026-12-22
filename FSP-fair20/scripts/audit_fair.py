"""Check all budgets and digests, then recount alarms/events independently from NPZ."""
from score_run_fair import *
from audit20 import check_log,same
from supplement20 import identity,namesA,namesB
from collections import Counter
import json

def fit_checks():
    cost=Counter()
    for g in ('dev','E2','E4'):
        for s in range(3 if g=='dev' else 20):
            for m in (tuple(ABL) if g=='E4' else ALL+('EqualMix',)):
                f=fitted(g,s,m)
                meta=read(f.with_suffix('.json'))
                assert meta['code']==digest(train_sources(m))
                assert meta['sha256']==hashfile(f) and meta['seed']==seed_for(g,s)
                assert meta['method']==m and meta['budget']==meta['used']==BUDGET[g][0]
                if m=='EqualMix':
                    assert meta['paired']=='Minimax'
                    continue
                if m=='Minimax':
                    assert meta['per_expert']==170000 and meta['per_cell']==5000
                    w,M=np.array(meta['weights']),np.array(meta['matrix'])
                    same(w.sum(),1.)
                    same((w@M).max(),meta['value'])
                    for i in range(7):
                        path1=f.parent/'experts'/f'policy{i}.npz'
                        assert hashfile(path1)==read(path1.with_suffix('.json'))['sha256']
                if m in ('Posterior','OneStep'):
                    assert meta['branch_episodes']==(0 if m=='Posterior' else 910000)
                if m=='FSP' or g=='E4':
                    assert len(meta['checkpoints'])==meta['rounds'] and meta['B']>=0.
                cost[g+'_fits']+=1
                cost[g+'_train']+=meta['used']
    assert cost['dev_fits']==36 and cost['E2_fits']==240 and cost['E4_fits']==200
    for m in ALL:
        a=read(OUT/'dev'/f'{m}.json')
        b=read(OUT/'refined'/f'{m}.json')
        assert a['raw']==[hashfile(fitted('dev',s,m)) for s in range(3)]
        assert a['episodes']==2618000 and b['episodes']==2761500
        assert b['previous']==hashfile(OUT/'dev'/f'{m}.json')
        assert a['chosen']==a['final'][0]
        ok=[r for r in b['final'] if r['mean']['FPR']<=.005]
        assert b['chosen']==(ok or b['final'])[0] and b['chosen']['opt']==b['settings']
        cost['tuning_episodes']+=a['episodes']+b['episodes']
    return cost

def audit():
    if not __debug__: raise RuntimeError('assertions required')
    ver=check_seal()
    start=time.monotonic()
    totals=fit_checks()
    cal=read(ROOT/'calibration.json')
    assert cal['reference_count']==100000 and cal['reference_delta']==.01
    hashes={}
    for g in ('E2','E4'):
        b,o,n=BUDGET[g]
        labels=choices(g)
        for s in range(20):
            check=set()
            for m in labels:
                f=path('records',g,s,m)
                r=read(f)
                assert r['version']==ver and r['method']==m and r['seed_index']==s
                base,opt,flags=spec(m,read(LOCK))
                assert r['base']==base and r['dependencies']==dependencies(g,s,base)
                assert r['train_used']==(0 if not base or m in RULE_MODES else b)
                assert r['upper_alpha']==UP and r['lower_alpha']==LOW
                assert r['orlc_used']==o and r['crn_per_scenario']==n
                assert r['orlc_seed']==(710000000 if g=='E2' else 730000000)+s
                seeds=test_seeds(g,s,n)
                assert r['eval_seed_start']==seeds[0] and r['confirmation_seed']==seeds[-1]+1
                opp=path('responses',g,s,m,'.npz')
                a=read(opp.with_suffix('.json'))
                assert hashfile(opp)==a['sha256']==r['response_sha256']
                assert a['version']==ver and a['used']==o and a['seed']==r['orlc_seed']
                same(r['W_hi'],225.*min(1.,a['vhi'])-cal['jlo'])
                if m not in RULE_MODES:
                    pol=path('frozen',g,s,m,'.npz')
                    data=read(pol.with_suffix('.json'))
                    assert hashfile(pol)==data['sha256']==r['policy_sha256']
                    assert data['option']==opt and data['flags']==flags and data['version']==ver
                    if opt is None:
                        with np.load(pol) as frozen, np.load(fitted(g,s,base)) as original:
                            for arr in ('hD','pD'):
                                assert np.array_equal(frozen[arr],original[arr])
                samples=r['candidate_means']
                assert set(samples)==set(COMMON[g])|{'S1','S2','S3','S4','S5','S6','ORLC_BR'}
                assert r['strongest_candidate']==max(samples,key=samples.get)
                same(r['W_mean'],max(samples.values()))
                same(r['W_common'],max(x for k,x in samples.items() if k!='ORLC_BR'))
                same(r['W_lo'],lower(r['W_mean'],n))
                assert -SPAN<=r['W_holdout']<=SPAN
                own=r['self_eval_dJ']
                same(r['delta_under'],None if own is None else r['W_lo']-own)
                if own is not None:
                    same(own,samples[base] if base in COMMON[g] else samples['S1'] if base=='Nominal_Q' else r['L_mean'])
                log=f.with_suffix('.npz')
                check.add(check_log(log,r,g,s,seeds))
                with np.load(log,allow_pickle=False) as file:
                    assert int(file['policy_mode'])==RULE_MODES.get(m,OPP_TRIE)
                    assert np.bincount(file['actions'][:6].ravel(),minlength=5).tolist()==r['actions']
                totals[g+'_records']+=1
                totals[g+'_orlc']+=o
                totals[g+'_fixed']+=6*n
                totals[g+'_idle']+=n
                totals[g+'_additional_opponents']+=(len(samples)-6)*n
                totals[g+'_confirm']+=n
                totals['events']+=r['counts']['events']
                totals['negatives']+=r['counts']['fp']+r['counts']['tn']
                totals['inversions']+=int(r['W_lo']>r['W_hi']+1.e-8)
                hashes[f.relative_to(HOME).as_posix()]=hashfile(f)
            assert len(check)==1
            print(g,s,len(labels),'verified',round(time.monotonic()-start,1),flush=True)
        assert totals[g+'_records']==20*len(labels)
    code=identity()
    for s in range(20):
        for t,names,b in [('TierA',namesA,100000),('TierB',namesB,1200000)]:
            f=OUT/'supplement'/t/f'seed_{s:02d}.json'
            data=read(f)
            assert data['code']==code and set(data['results'])==set(names)
            if t=='TierB':
                assert data['train']==600000
                assert data['policy_sha256']==hashfile(OUT/'supplement'/f'model_{s:02d}.npz')
                totals['supplement_train']+=600000
            for name,item in data['results'].items():
                assert item['budget']==b
                totals[t+'_episodes']+=b
                if t=='TierA': totals['tierA_violations']+=int(item['violated'])
            hashes[f.relative_to(HOME).as_posix()]=hashfile(f)
    assert totals['E2_train']==336000000 and totals['E4_train']==180000000
    assert totals['TierA_episodes']==12000000 and totals['TierB_episodes']==144000000
    assert totals['E2_orlc']+totals['E4_orlc']==20*sum(len(choices(g))*BUDGET[g][1] for g in COMMON)
    result=dict(version=ver,lock=hashfile(LOCK),totals=dict(totals),records=hashes,source=hashfile(Path(__file__)))
    put(OUT/'audit.json',result)
    print('VERIFIED',dict(totals),flush=True)
    return result
if __name__=='__main__':
    audit()
