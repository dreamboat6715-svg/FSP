"""Check provenance, infer at seed level, and reconstruct episode denominators."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import hashlib, json, math, re
import numpy as np, pandas as pd
from scipy.stats import binomtest
from fixture import here,sha
os.chdir(here)
out=Path('summary')
src=Path('data')
primary='FSP_One'
names=['B0_NoInspect','B1_Random','B2_AgeGreedy','B3_VoIRule','B4_NominalBR','B5_MixBR','B6_FSP_Q','B7_OS_MCCFR',
       'Cert_FSP','FSP_Balance','FSP_Care','FSP_Efficient','FSP_Mixed','Rule_Fixed','FSP_Screen','FSP_Project','Rule_Prior',primary,'Abl_NoFSP']
metrics=['loss','fpr','recall']
idx=['seed','method']
seeds=list(range(7150,7170))
def write(d,n):
    d.to_csv(out/(n+'.csv'),index=False,encoding='utf-8-sig',float_format='%.15g')
def same(a,b,tol=1e-8):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)
def load(n):
    x=pd.read_csv(src/(n+'.csv'))
    assert set(x.seed)==set(seeds)
    assert np.isfinite(x.select_dtypes('number')).all().all()
    return x
def provenance():
    protocol=json.loads((src/'protocol.json').read_text())
    for name,h in protocol['hashes'].items():
        p=here.parent/name
        assert sha(p)==h,name
    ok=json.loads((src/'ok.json').read_text())
    assert len(ok)==204 and set(ok)=={p.name for p in src.glob('*.csv')}
    for n,h in ok.items():assert sha(src/n)==h,n
    assert protocol['methods']==19 and protocol['primary']==primary
    assert protocol['targets']==['mean_loss','idle_episode_fpr','attack_episode_recall']
    assert protocol['test_seeds']==[7150,7169] and not set(protocol['dev_seeds']).intersection(seeds)
    assert protocol['upper']==600000 and protocol['lower']==30000 and protocol['candidates']==10
    assert protocol['per_seed_episodes']==8000000 and protocol['reference']==150000
    log=(src/'progress.log').read_text()
    assert 'seeds=20 train_budget=8000000' in log and 'eval_hi=600000 eval_lo=30000' in log
    for phase,k in [('train',100),('eval',380)]:
        assert list(map(int,re.findall('^'+phase+r' (\d+)/'+str(k),log,re.M)))==list(range(1,k+1))
    return protocol
def policies():
    prior=pd.read_csv('prior.csv').sort_values(['h1','h2'])
    assert len(prior)==414 and not prior.duplicated(['h1','h2']).any()
    step=prior.h2.ne(0)
    same((((prior.h2[step]-1)//20736)%8).values,prior.a[step].values)
    g=prior[[f'gap{i}' for i in range(5)]].values
    unit=np.exp(-np.where(g>=0,g,np.inf)/.02)
    unit/=unit.sum(axis=1)[:,None]
    weights=[]; controls=set()
    for seed in seeds:
        def prob(name):
            csv=src/f'{name}_{seed}.csv'
            if name=='Abl_NoFSP':controls.add(sha(csv))
            p=pd.read_csv(csv).sort_values(['h1','h2'])
            same(p[['h1','h2']].values,prior[['h1','h2']].values)
            z=p[[f'p{i}' for i in range(5)]].values
            same(z.sum(axis=1),1.,1.e-12)
            assert z.min()>=0. and (z[g<0]==0).all()
            return z
        q=prob(primary);b=prob('Abl_NoFSP')
        same(b,unit,1e-12)
        tv=np.abs(q-b).sum(axis=1)/2
        weights.append(dict(seed=seed,n_history=len(prior),diff_rows=int((tv>1e-8).sum()),largest_TV=tv.max(),
                     root_TV=float(np.sum(tv[~step]*prior.mass[~step].values))))
    assert len(controls)==1
    w=pd.DataFrame(weights);write(w,'policy_checks')
    return w
def counts(g):
    cols="attacked hit alarm mismatch attempt_hit valid_hit jobs returned invalid alerts accepted_n late pos tp fp neg total_pos long_jobs win_tp blocked".split()
    assert (g[cols]>=0).all().all() and (g[cols]%1==0).all().all()
    assert g.N.eq(30000).all() and (g.attacked<=g.N).all()
    assert ((g.hit<=g.valid_hit)&(g.valid_hit<=g.attempt_hit)&(g.attempt_hit<=g.attacked)).all()
    assert ((g.hit<=g.alarm)&(g.alarm<=g.N)&(g.alarm<=g.alerts)).all()
    assert ((g.mismatch<=g.alarm)&(g.alarm<=g.hit+g.mismatch)).all()
    assert ((g.win_tp>=g.hit)&(g.win_tp<=g.alerts)&(g.alerts<=g.returned-g.invalid)).all()
    assert ((g.jobs<=2*g.N)&(g.long_jobs<=g.jobs)).all()
    assert ((g.tp<=g.pos)&(g.fp<=g['neg'])&(g.pos<=g.total_pos)&(g.total_pos<=3*g.N)).all()
    same(g.returned+g.late,g.jobs);same(g.blocked+g.accepted_n,g.alerts)
    same(g.pos+g['neg'],4*g.N);same(g.tp+g.fp,g.alerts)
    assert g.late.eq(0).all()
def validate():
    a=load('raw').sort_values(idx).reset_index(drop=True)
    c=load('common').sort_values(idx+['scenario']).reset_index(drop=True)
    w=load('worst').sort_values(idx).reset_index(drop=True)
    r=load('reference')
    assert len(a)==len(w)==380 and len(c)==2660 and len(r)==20
    for v in (a,c,w):
        assert set(v.method)==set(names)
        assert v.groupby(idx).size().eq(7 if v is c else 1).all() and v.groupby(idx).ngroups==380
    assert a[idx].equals(w[idx]) and set(c.scenario)==set(range(7))
    assert not c.duplicated(idx+['scenario']).any() and r.n.eq(150000).all()
    base=a[a.method.isin(names[4:9])]
    assert len(base)==100 and base.train_episodes.eq(8000000).all() and base.train_episodes.sum()==800000000
    assert (a[a.method.isin(names[:4]+['Rule_Fixed','Rule_Prior','Abl_NoFSP'])].train_episodes==0).all()
    assert a[a.method!= 'Cert_FSP'].B_out.eq(-1).all()
    cert=a[a.method=='Cert_FSP'];one=a[a.method==primary]
    for k in ['rounds','selected_round','table_rows','train_episodes']:same(cert[k].values,one[k].values)
    same(cert.B_out,42*(cert.train_hiD+cert.train_hiA-1))
    same(r['mean']-r.low,42*math.sqrt(math.log(800/.0125)/300000))
    same(a.W_est-a.W_lo,84*math.sqrt(math.log(800*10/.025)/60000))
    assert ((a.W_hi>=a.W_lo)&(a.W_est>=a.W_lo)).all()
    counts(c);counts(w)
    same(a.d2+a.d3,a.W_est);same(w.jobs,a.def_actions*w.N);same(w.accepted_n,a.accepted*w.N)
    same(c.d2+c.d3,c.loss);same(c.actions*c.N,c.jobs);same(c.long*c.N,c.long_jobs)
    same(c.accepted*c.N,c.accepted_n)
    assert (c.false_sw<=c.accepted+1.e-10).all()
    clean=c[c.scenario==6].reset_index(drop=True)
    six=c[c.scenario!=6]
    same(six.attacked,six.N)
    assert (clean[['attacked','hit','win_tp','pos','total_pos']]==0).all().all()
    same(clean.alarm,clean.mismatch);same(clean.loss,a.idle_loss)
    same(a.script_mean_loss,six.groupby(idx).loss.mean().values)
    assert c[c.method=='B0_NoInspect'][['jobs','alerts','hit','alarm']].eq(0).all().all()
    assert (a.W_est.values>=six.groupby(idx).loss.max().values-1e-8).all()
    average=six.groupby(idx)[['loss','brake','stop','false_sw','cool_hit','unfinished','actions','fallback']].mean()
    pooled=six.groupby(idx)[['N','attacked','hit','alarm','attempt_hit','valid_hit','alerts','win_tp','blocked','tp','fp','neg','pos','total_pos','mismatch']].sum()
    t=average.join(pooled).reset_index()
    assert (t['N']==180000).all() and t[idx].equals(clean[idx]) and t[idx].equals(a[idx])
    t['normal_N']=clean.N;t['normal_alarm']=clean.alarm
    t['fpr']=clean.alarm/clean.N;t['recall']=t.hit/t.attacked
    t['coverage']=t.attempt_hit/t.attacked
    t['opportunity_TPR']=t.tp/t.pos;t['opportunity_FPR']=t.fp/t['neg']
    t['full_period_TPR']=t.tp/t.total_pos
    t['unmatched_alert_probability']=t.mismatch/t.attacked
    for k in ['W_est','W_lo','W_hi','idle_loss','idle_false_sw','nominal_loss']:t[k]=a[k]
    t['worst_recall']=w.hit/w.attacked.replace(0,np.nan)
    t['worst_false_switch']=a.false_sw;t['worst_brake']=a.brake
    assert t[metrics].notna().all().all()
    write(t,'per_seed')
    scene=c.groupby(['method','scenario'],as_index=False).agg(
        loss=('loss','mean'),n=('N','sum'),positive=('attacked','sum'),hit=('hit','sum'),alarms=('alarm','sum'),
        nonmatching=('mismatch','sum'),failed=('invalid','sum'),unaccepted=('blocked','sum'),braking=('brake','mean'),
        false_switch=('false_sw','mean'),fraction_fallback=('fallback','mean'))
    scene['fpr']=np.where(scene.scenario==6,scene.alarms/scene.n,np.nan)
    scene['recall']=scene.hit/scene.positive.replace(0,np.nan)
    write(scene,'scenarios')
    return t

def evaluate(t):
    # Each training seed has its own shared random panel. The same indices are paired throughout.
    draws=np.random.default_rng(507317).integers(0,len(seeds),(20000,len(seeds)))
    means=t.groupby('method').mean(numeric_only=True).reindex(names)
    table=means[metrics+['W_est','W_lo','W_hi','brake','false_sw','stop','actions','coverage','fallback',
                         'opportunity_TPR','opportunity_FPR','full_period_TPR','unmatched_alert_probability','worst_recall',
                         'worst_false_switch','worst_brake','idle_loss','idle_false_sw','nominal_loss']].copy()
    totals=t.groupby('method')[['attacked','hit','normal_N','normal_alarm','blocked','win_tp']].sum().reindex(names)
    same(table.fpr,totals.normal_alarm/totals.normal_N)
    same(table.recall,totals.hit/totals.attacked)
    write(totals.reset_index(),'counts')
    stats=[];tests=[]
    for m in metrics:
        vals=t.pivot(index='seed',columns='method',values=m).reindex(columns=names,index=seeds)
        direction=-1 if m=='recall' else 1
        table[m+'_rank']=(table[m].round(12)*direction).rank(method='min').astype(int)
        for a in names:
            s=vals[a].values
            lo,hi=np.quantile(s[draws].mean(axis=1),[.025,.975])
            stats.append(dict(method=a,metric=m,mean=s.mean(),lo=lo,hi=hi,sd=s.std(ddof=1)))
            if a==primary:continue
            delta=vals[primary].values-s
            lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975])
            d=direction*delta
            win=int((d< -1e-12).sum())
            lose=int((d>1e-12).sum())
            p=binomtest(win,win+lose,p=.5).pvalue if win+lose else 1.
            tests.append(dict(target=primary,against=a,metric=m,diff=delta.mean(),lo=lo,hi=hi,
                        wins=win,ties=len(seeds)-win-lose,losses=lose,p_sign=p))
    write(pd.DataFrame(stats),'intervals')
    tests=pd.DataFrame(tests).sort_values('p_sign',kind='stable')
    tests['holm']=np.minimum(1.,np.maximum.accumulate(tests.p_sign.to_numpy()*np.arange(len(tests),0,-1)))
    tests=tests.sort_values(['against','metric'])
    assert len(tests)==54 and ((tests.wins+tests.ties+tests.losses)==20).all()
    write(tests,'paired')
    dominance=[]
    scores=table[metrics].to_numpy()*np.array([1,1,-1])
    for i,a in enumerate(names):
        d=scores-scores[i]
        beat=[names[j] for j in range(len(names)) if (d[j]>1e-12).all()]
        dominated=[names[j] for j in range(len(names)) if (d[j]<=1e-12).all() and (d[j]<-1e-12).any()]
        order=[m for j,m in enumerate(metrics) if d[:,j].min()>=-1e-12]
        dominance.append(dict(method=a,best_on='|'.join(order),first_all=len(order)==3,
                             pareto=not dominated,dominated_by='|'.join(dominated),strict_win_count=len(beat),
                             strictly_better_on_all='|'.join(beat)))
    write(pd.DataFrame(dominance),'dominance')
    write(table.reset_index(),'overview')
    print(table[metrics+['loss_rank','fpr_rank','recall_rank','W_est']].round(7).to_string())
    print(tests[tests.against.isin(['Cert_FSP','FSP_Balance','FSP_Efficient','Abl_NoFSP'])].round(7).to_string(index=False))
    return dominance
def run():
    out.mkdir(exist_ok=True)
    plan=provenance()
    q=policies()
    t=validate()
    dom=evaluate(t)
    audit=dict(passed=True,primary=primary,seed_count=20,training_instances=100,
                train_episodes=800000000,calibration_paths=7140000,calibration_references=420000,
                test_deployments=len(t),upper_episodes=len(t)*plan['upper'],lower_episodes=len(t)*plan['lower']*10,
                idle_episodes=len(t)*plan['lower'],extra_reference=20*plan['reference'],
                six_episodes_per_method=3600000,idle_episodes_per_method=600000,
                primary_comparisons=54,resamples=20000,all_raw_hashes=True,
                changed_history_rows_mean=q.diff_rows.mean(),max_seed_TV=q.largest_TV.max(),
                mains=[v for v in dom if v['method']==primary],
                first_on_all=[v['method'] for v in dom if v['first_all']],
                replay_checks=json.loads(Path('checks.json').read_text()),training_certificate_transferred=False,
                tables={file.name:sha(file) for file in sorted(out.glob('*.csv'))})
    (out/'checks.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    print('Independent checks passed.')
if __name__=='__main__':run()
