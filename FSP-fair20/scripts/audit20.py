"""Independent replay-log accounting. Does not import the scoring implementation."""
import os, sys, math, json, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbtc_fsp.storage20 import ROOT,METHODS,BUDGET,RULES,read,put,hashfile,model_path,group_seed
FINAL=ROOT/'final'
def same(x,y):
    if x is None or y is None:
        assert x is None and y is None,(x,y)
    elif not math.isclose(x,y,abs_tol=1e-11,rel_tol=1e-12):
        raise ValueError(f'{x} != {y}')
def check_log(path,r,g,s,crn):
    n=BUDGET[g][2]
    assert hashfile(path)==r['event_log_sha256']
    with np.load(path,allow_pickle=False) as d:
        assert list(d['scenarios'])==['S1','S2','S3','S4','S5','S6','Idle']
        assert list(d['labels'])==['clean','jamming','delay','replay','decoy','outage']
        assert np.array_equal(d['seeds'],crn)
        ref=d['passive_completion']
        comp=d['completion']
        y=d['truth']
        verdict=d['outcome']
        switch=d['accepted']>0
        brake=d['braked'].any(axis=-1)
        returned=d['return_s']
        act=d['actions']
    assert comp.shape==(7,n,3) and ref.shape==(n,3)
    assert comp.max()<=75 and comp.sum(axis=2).min()>=168.75 and ref.sum(axis=1).min()>=168.75
    assert y.shape==(7,n,4,2) and verdict.max()<=3 and y.max()<=5
    assert not np.any(verdict[:,:,3,:]) and np.array_equal(returned>0,verdict>0)
    assert np.all(~switch | (verdict==2))
    assert act.max()<=4
    for j in (0,1):
        for t in range(3):
            expected=np.select([act[:,:,t]==1+2*j,act[:,:,t]==2+2*j],[17+15*t,32+15*t],default=0)
            assert np.array_equal(returned[:,:,t,j],expected)
    # Detect a first slot independent of the forward implementation. Scan backwards
    # collecting the OR of all later alerts in the same contiguous run and link.
    target=np.isin(y,(1,2,3))
    alarm=verdict==2
    hits=alarm.copy()
    acts=switch.copy()
    starts=target.copy()
    for t in (2,1,0):
        joined=y[:,:,t]==y[:,:,t+1]
        starts[:,:,t+1]&=~joined
        hits[:,:,t]|=joined & hits[:,:,t+1]
        acts[:,:,t]|=joined & acts[:,:,t+1]
    pos=target[:,:,:3,:]
    al=alarm[:,:,:3,:]
    pseudo=(y[:,:,:3,:]==4)
    negative=~pos
    benign=negative & ~pseudo
    fp=negative & al
    delta=comp.astype(np.float64).sum(2)-ref.astype(np.float64).sum(1)[None,:]
    wrong=negative & switch[:,:,:3,:]
    fields=dict(tp=pos&al,fp=fp,tn=negative&~al,fn=pos&~al,events=starts,detected_events=starts&hits,
        eligible_events=starts[:,:,:3],accepted_events=starts&acts,braked_any=brake,false_switches=wrong,
        cooldown_rejections=alarm&~switch,tail_positive=target[:,:,3],jobs=verdict>0,invalid=verdict==3,
        benign_negative=benign,benign_fp=benign&al,decoy_negative=pseudo,decoy_fp=pseudo&al,
        covered_positive=pos&(verdict[:,:,:3,:]>0),accepted_tp=pos&switch[:,:,:3,:])
    for i,name in enumerate(['S1','S2','S3','S4','S5','S6','Idle','pooled']):
        x=r if i==7 else r['scenarios'][name]
        sl=slice(0,6) if i==7 else i
        c=x['counts']
        assert c['episodes']==delta[sl].size
        same(c['loss'],float(delta[sl].sum()))
        for k,m in fields.items():
            assert c[k]==int(np.count_nonzero(m[sl])),(path,name,k)
        same(x['L_mean' if i==7 else 'loss'],float(delta[sl].mean()))
        same(x['FPR'],c['fp']/(c['fp']+c['tn']) if c['fp']+c['tn'] else None)
        same(x['DR'],c['detected_events']/c['events'] if c['events'] else None)
        same(x['false_switches'],c['false_switches']/c['episodes'])
        same(x['braking_prob'],float(brake[sl].mean()))
    same(r['L_max'],float(delta[:6].mean(axis=1).max()))
    same(r['idle_loss'],float(delta[6].mean()))
    same(r['idle_false_switches'],float(wrong[6].sum()/n))
    assert (r['counts']['fp']+r['counts']['tn'],r['counts']['events'],r['counts']['eligible_events'])==(24*n,9*n,8*n)
    return hashlib.sha256(ref.tobytes()).hexdigest()
def audit():
    if not __debug__:
        raise RuntimeError('Do not disable assertions')
    old=read(ROOT/'manifest.json')
    cur=read(FINAL/'manifest.json')
    for f,sha in old['files'].items():
        assert hashfile(ROOT.parents[1]/f)==sha
    assert cur['base_version']==old['version'] and cur['lock']==hashfile(ROOT/'dev/locked.json')
    assert cur['source']==hashfile(Path(__file__).with_name('confirm20.py'))
    jlo=read(ROOT/'calibration.json')['jlo']
    totals=dict(train=0,orlc=0,scenarios=0,idle=0,events=0,eligible_events=0,negatives=0,candidates=0,
                records=0,refit_policies=0,inversions=0,raw_rechecked=0)
    prerecords=0
    for g in METHODS:
        b,o,n=BUDGET[g]
        for s in range(20):
            a=read(ROOT/g/f'seed_{s:02d}.json')
            doc=read(FINAL/g/f'seed_{s:02d}.json')
            assert doc['version']==cur['version'] and a['version']==old['version']
            assert a['complete'] and doc['complete'] and set(doc['reports'])==set(METHODS[g])
            lo=(301000000 if g=='E2' else 401000000)+20000*s
            crn=np.arange(lo,lo+n)
            paired_ref=set()
            for m,r in doc['reports'].items():
                changed=(g=='E4' or m=='Certified_FSP')
                base=FINAL if changed else ROOT
                path=base/'records'/g/f'{s:02d}'/(m+'.json')
                assert read(path)=={k:v for k,v in r.items() if k!='record_directory'}
                assert r['version']==(cur['version'] if changed else old['version'])
                assert r['eval_seed_start']==lo and r['crn_per_scenario']==n
                assert r['orlc_used']==o and r['train_used']==(0 if m in RULES else b)
                if m not in RULES:
                    fit=model_path(g,s,m)
                    meta=read(fit.with_suffix('.json'))
                    assert meta['seed']==group_seed(g,s) and meta['budget']==b and meta.get('used',b)==b
                    assert hashfile(fit)==meta['sha256']==r['dependencies'][m]
                    saved=base/'frozen'/g/f'{s:02d}'/(m+'.npz')
                    assert hashfile(saved)==r['policy_sha256']==read(saved.with_suffix('.json'))['sha256']
                    if changed:
                        assert read(saved.with_suffix('.json'))['settings']==cur['settings']
                    totals['refit_policies']+=1
                paired_ref.add(check_log(path.with_suffix('.npz'),r,g,s,crn))
                if changed:
                    prev=a['reports'][m]
                    raw=ROOT/'records'/g/f'{s:02d}'/(m+'.npz')
                    assert hashfile(raw)==prev['event_log_sha256']
                    paired_ref.add(check_log(raw,prev,g,s,crn))
                    if 'before_calibration' in prev:
                        assert prev['before_calibration']==r['before_calibration']
                        totals['raw_rechecked']+=1
                    prerecords+=1
                else:
                    assert a['reports'][m]==read(path)
                assert set(r['candidate_means'])>={f'S{i}' for i in range(1,7)} and 'ORLC_BR' in r['candidate_means']
                w=max(r['candidate_means'].values())
                same(r['W_mean'],w)
                same(r['lower_alpha'],.02/3120)
                same(r['upper_alpha'],.02/340)
                same(r['W_lo'],max(-56.25,w-112.5*math.sqrt(math.log(3120/.02)/(2*n))))
                assert r['W_hi']<=225-jlo+1e-8
                totals['inversions']+=int(r['W_lo']>r['W_hi']+1e-8)
                same(r['delta_under'],None if r['self_eval_dJ'] is None else r['W_lo']-r['self_eval_dJ'])
                for k,val in dict(records=1,train=r['train_used'],orlc=o,scenarios=6*n,idle=n,events=9*n,
                      eligible_events=8*n,negatives=24*n,candidates=len(r['candidate_means'])).items():
                    totals[k]+=val
            assert len(paired_ref)==1
            print('checked',g,s,flush=True)
    assert totals==dict(train=266000000,orlc=364000000,scenarios=18720000,idle=3120000,events=28080000,
         eligible_events=24960000,negatives=74880000,candidates=3120,records=340,refit_policies=240,
         inversions=0,raw_rechecked=40),totals
    assert prerecords==160
    put(FINAL/'audit.json',dict(final=totals,extra_archived_rows=prerecords,
        unique_event_files=340+prerecords,version=cur['version'],auditor=hashfile(Path(__file__))))
    print(totals,flush=True)
if __name__=='__main__':
    audit()
