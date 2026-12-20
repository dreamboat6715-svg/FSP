"""Read-only validation of the source CSVs. Writes derived tables only."""
from pathlib import Path
import hashlib,json,os,math,sys
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import pandas as pd,numpy as np
from scipy.stats import binomtest
here=Path(__file__).resolve().parent;os.chdir(here)
out=Path('tables');out.mkdir(exist_ok=True)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(df,path):
    df.to_csv(out/(path+'.csv'),encoding='utf-8-sig',float_format='%.12g',index=False)
def require(x):
    if not x:raise AssertionError('failed numerical cross-check')
def same(x,y,t=1e-9):np.testing.assert_allclose(x,y,rtol=0,atol=t)
old=pd.read_csv('../results/tierB_results.csv')
ep=old[old.exp=='E3'].copy()
original=ep.method.unique().tolist()
methods=original+['FSP_Mode','FSP_Project','FSP_Quiet','Rule_Prior','FSP_Local']
care_names=['FSP_Project','FSP_Care','FSP_Mixed','FSP_Reserve']
assert len(original)==9 and len(ep)==90 and (ep.groupby('method').size()==10).all()
def source():
    assert ep.brake.eq(1.).sum()==89
    assert np.isclose(ep.brake.min(),29999/30000)
    assert ep.p95_2.eq(21).all() and ep.p95_3.eq(21).all()
    assert ep[ep.method.str.startswith(('B4','B5','B6','B7','Cert'))].train_episodes.eq(8_000_000).all()
    actual=ep.groupby('method').mean(numeric_only=True)
    reported=pd.read_csv('../results/summary_E3_main.csv').set_index('method').loc[actual.index]
    for k in reported.columns.intersection(actual.columns):same(actual[k],reported[k])
    sub=ep[ep.method=='Cert_FSP']
    record=old[old.exp=='E5'].copy()
    bad=record.method=='A4_LastRound'
    assert len(sub)==bad.sum()==10 and (sub.selected_round<sub.rounds).all()
    same(sub.B_out.values,record.loc[bad,'B_out'].values)
    record.loc[bad,['B_out','B_out_over_Jmax','train_hiD','train_hiA']]=np.nan
    save(record.drop(columns='worst_attacker'),'old_E5_checked')
    save(old.groupby(['exp','scenario','method'],as_index=False).agg(seeds=('seed','nunique'),minimum=('train_episodes','min'),maximum=('train_episodes','max')),'archived_budgets')
    assert min(pd.read_csv('../results/summary_E3_paired.csv').p_holm)>.05
    return dict(original_seeds=10,brake_equal_one=89,p95_both_21=90,old_certificate_to_span=float(sub.B_out.mean()/42),A4_inapplicable=10)
def read(name,ns,lo,labs,K,family):
    d=Path('results')/name
    checks=json.loads((d/'ok.json').read_text())
    assert all(digest(d/f)==v for f,v in checks.items())
    if name!='care':
        plan=json.loads((d/'plan.json').read_text())
        assert plan['seeds']==ns and plan['start']==lo and plan['family']==family
        for file,h in plan['hashes'].items():
            assert digest(Path(file) if file in ('project.hpp','run.py','balance.hpp','final_run.py') else Path('../src')/file)==h
    m=pd.read_csv(d/'raw.csv');p=pd.read_csv(d/'common.csv')
    assert len(m)==ns*len(labs) and len(p)==7*len(m)
    assert sorted(m.method.unique())==sorted(labs) and sorted(m.seed.unique())==list(range(lo,lo+ns))
    assert not m.duplicated(['seed','method']).any() and not p.duplicated(['seed','method','scenario']).any()
    assert set(p.scenario)==set(range(7)) and p.N.eq(30000).all()
    assert (m.W_lo<=m.W_est).all() and (m.W_est<=m.W_hi).all()
    for frame in [m,p]:
        assert ((frame.brake<=1.0000001)&(frame.stop>=0)&(frame.stop<=frame.brake+1e-10)).all()
        for col in ['brake','stop','false_sw','cool_hit','unfinished']:
            same(frame[col]*30000,np.rint(frame[col]*30000),1e-7)
    same(p.actions,p.short+p.long)
    same(p.loss,p.d2+p.d3)
    same(m.W_est-m.W_lo,np.full(len(m),84*math.sqrt(math.log(K*family/.025)/60000)))
    idx=['seed','method']
    aux=p[p.scenario!=6].groupby(idx).mean(numeric_only=True).reset_index()
    paired=m.merge(aux,on=idx,suffixes=('','_six'),validate='one_to_one')
    assert len(paired)==len(m)
    same(paired.loss,paired.script_mean_loss)
    for k,j in [('idle_loss',6),('nominal_loss',0),('decoy_loss',2),('delay_loss',3),('slotlock_loss',4),('link2_loss',5)]:
        if k in m:same(m.set_index(idx)[k].sort_index(),p[p.scenario==j].set_index(idx).loss.sort_index())
    assert (m.W_est.values+1.e-9>=p[p.scenario<6].groupby(idx).loss.max().reindex(m.set_index(idx).index).values).all()
    return m,p,aux
def replay():
    a,_,_=read('replay',1,1000,methods,10,400)
    b=ep[ep.seed==1000].set_index('method').loc[original]
    a=a.set_index('method').loc[original]
    cols=b.select_dtypes('number').columns
    delta=(b[cols]-a[cols]).abs()
    worst=delta.max().max()
    save(delta.reset_index(),'replay_error')
    assert worst<1e-6,worst
    return dict(seed=1000,compared_methods=9,numeric_fields=len(cols),max_absolute_error=float(worst))
def mean_table(x,cols,order):
    y=x.groupby('method')[cols].mean().reindex(order)
    y['seeds']=x.groupby('method').size()
    return y.reset_index()
def infer(frame,metrics,targets,group):
    rng=np.random.default_rng(20261219)
    res=[]
    for t in targets:
        for col in metrics:
            z=frame.pivot(index='seed',columns='method',values=col)
            ix=rng.integers(0,len(z),size=(20000,len(z)))
            for m in z.columns:
                if t==m:continue
                v=(z[t]-z[m]).to_numpy();assert np.isfinite(v).all()
                v[abs(v)<1e-10]=0
                w=int((v<0).sum());l=int((v>0).sum())
                lo,hi=np.quantile(v[ix].mean(1),[.025,.975])
                res.append(dict(panel=group,target=t,baseline=m,metric=col,delta=v.mean(),ci_lo=lo,ci_hi=hi,
                    wins=w,losses=l,ties=len(z)-w-l,p=binomtest(w,w+l).pvalue if w+l else 1.))
    return pd.DataFrame(res)
def holm(tab):
    tab=tab.sort_values('p').reset_index(drop=True)
    tab['holm']=np.minimum(1.,np.maximum.accumulate(tab.p.to_numpy()*np.arange(len(tab),0,-1)))
    return tab.sort_values(['panel','target','baseline','metric'])
main_cols=['W_lo','W_est','W_hi','brake','stop','false_sw','cool_hit','unfinished','idle_loss','idle_false_sw','nominal_loss','script_mean_loss']
extra=['def_actions','def_S','def_L','fallback_rate','d2','d3','p95_2','p95_3','decoy_loss','slotlock_loss','delay_loss','link2_loss']
common_cols=['loss','brake','stop','false_sw','cool_hit','unfinished','actions','d2','d3','short','long','accepted']
scores=['W_est','W_hi','brake','stop','false_sw','cool_hit','unfinished','idle_loss','idle_false_sw','nominal_loss','script_mean_loss']
ops=['loss','brake','stop','false_sw','cool_hit','unfinished']
def rankset(tab,cols,panel):
    rows=[]
    for col in cols:
        best=tab[col].min()
        winners=tab.loc[tab[col]<=best+1e-10,'method'].to_list()
        for method,x in zip(tab.method,tab[col]):
            rows.append(dict(panel=panel,metric=col,method=method,value=x,rank=1+int((tab[col]<x-1e-10).sum()),best=best,gap=x-best,leaders='|'.join(winners)))
    return pd.DataFrame(rows)
def analyze():
    audit=source()
    audit['replay']=replay()
    m,p,a=read('confirm',20,4100,methods,10,800)
    c,q,b=read('care',20,4100,care_names,7,800)
    for name in original[4:]:
        assert len(m[(m.method==name)&(m.train_episodes==8000000)])==20
    assert m[m.method.str.startswith('FSP_')].B_out.eq(-1).all()
    base=p[p.method=='FSP_Project'].sort_values(['seed','scenario'])
    alt=q[q.method=='FSP_Project'].sort_values(['seed','scenario'])
    same(base.select_dtypes('number'),alt.select_dtypes('number'))
    o=m[m.method=='FSP_Project'].sort_values('seed')
    oc=c[c.method=='FSP_Project'].sort_values('seed')
    same(o.W_hi,oc.W_hi)
    assert (o.W_est.values>=oc.W_est.values-1e-9).all()
    cm=pd.concat([a,b[b.method!='FSP_Project']],ignore_index=True)
    all_names=methods+care_names[1:]
    main=mean_table(m,main_cols+extra,methods);save(main,'main')
    guard=mean_table(c,main_cols,care_names);save(guard,'care')
    six=mean_table(cm,common_cols,all_names);save(six,'common_six')
    save(cm.sort_values(['seed','method']),'common_paired')
    by_scene=pd.concat([p,q[q.method!='FSP_Project']]).groupby(['method','scenario'],as_index=False)[common_cols].mean()
    save(by_scene,'common_by_scenario')
    ranks=pd.concat([rankset(main,scores+['decoy_loss','delay_loss','slotlock_loss','link2_loss','fallback_rate','d2','d3','p95_2','p95_3'],'E3'),rankset(six,ops,'common6'),rankset(guard,scores,'care')])
    save(ranks,'ranks')
    tests=holm(pd.concat([infer(m,scores,['FSP_Project'],'E3'),infer(cm,ops,['FSP_Project'],'common6')]))
    save(tests,'paired')
    follow=holm(pd.concat([infer(c,scores,care_names[1:],'care'),infer(cm,ops,care_names[1:],'common6')]))
    save(follow,'paired_care')
    paired=[]
    for name in methods:
        ref=m[m.method==name].sort_values('seed')
        dist=ref.W_lo.to_numpy()-o.W_hi.to_numpy()
        paired.append(dict(method=name,separated=int((dist>0).sum()),min_margin=dist.min(),mean_margin=dist.mean()))
    save(pd.DataFrame(paired),'separation')
    # Normalization is reported for the native FSP only. No transfer of B_out.
    tr=m[m.method=='Cert_FSP'].copy()
    tr['B_out_over_span']=tr.B_out/42
    same(tr.B_out_over_Jmax,tr.B_out/180)
    same(tr.B_out,42*(tr.train_hiD+tr.train_hiA-1))
    save(tr[['seed','B_out','B_out_over_Jmax','B_out_over_span','rounds','selected_round','table_rows']],'native_certificates')
    # Common, external comparison to a single lower bound on the game value.
    # The paired J0 term cancels. This is not an inherited training certificate.
    ref=pd.read_csv("results/confirm/reference.csv")
    assert len(ref)==20 and ref.n.eq(150000).all()
    same(ref['mean']-ref.low,np.full(20,42*np.sqrt(np.log(800/.0125)/300000)))
    floor=tr.set_index("seed").train_hiD
    candidates=pd.concat([m[['seed','method','W_hi']],c.loc[c.method!='FSP_Project',['seed','method','W_hi']]])
    ext=candidates.merge(ref[['seed','low']],on="seed",validate="many_to_one")
    ext["value_lower_total"]=159.-42*ext.seed.map(floor)
    ext["defense_upper_total"]=ext.W_hi+ext.low
    ext["external_gap"]=ext.defense_upper_total-ext.value_lower_total
    assert ext.external_gap.ge(-1e-9).all() and ext.defense_upper_total.le(159+1e-9).all()
    save(ext,'external_bounds')
    save(ext.groupby('method',as_index=False).agg(upper_mean=('external_gap','mean'),maximum=('external_gap','max'),below_20pct_span=('external_gap',lambda x: int((x<=8.4).sum()))),'external_summary')
    counts=[]
    for s in range(4100,4120):
        v=pd.read_csv('results/confirm/FSP_Project_'+str(s)+'.csv')
        assert v.shape==(9,8)
        for key,x in v.groupby('flag0'):
            votes=x[['idle','S0','L0','S1','L1']].sum().values
            assert votes.sum()>0
            freq=votes/votes.sum()
            pred=[0,1,3][np.argmax([0,2*(5*freq[1]-1),5*freq[3]-1])]
            assert x.chosen.eq(pred).all()
            counts.append(dict(seed=s,flag=key,p_short0=freq[1],p_short1=freq[3],chosen=pred))
    counts=pd.DataFrame(counts);save(counts,'support')
    shared=int(counts.chosen.eq(1).groupby(counts.seed).all().sum())
    ties=m[m.method=='Rule_Prior'].sort_values('seed')
    equal=int((abs(ties.W_est.values-o.W_est.values)<1e-10).sum())
    audit.update(confirmed=True,main_seeds=20,methods=14,unique_train_jobs=100,training_episodes=800000000,
        evaluation_settings=280,upper_samples=280*600000,lower_samples=280*30000*10,idle=280*30000,reference=20*150000,
        care_settings=80,care_upper=80*600000,care_lower=80*7*30000,care_idle=80*30000,care_reference=20*150000,
        primary_tests=len(tests),secondary_tests=len(follow),same_first_actions_as_rule=shared,W_equal_to_rule=equal,
        repeated_common_rows=len(base),frontier_defense_rollouts=17*7*30000*2,frontier_reference=7*30000*2,
        independent_confirm_seed_range=[4100,4119],primary='FSP_Project',new_training_certificate=False,
        files={p.name:digest(p) for p in out.glob('*.csv')})
    print(main[['method','W_est','W_hi','false_sw','stop','brake','script_mean_loss']].round(6).to_string(index=False))
    print(guard.round(6).to_string(index=False))
    print(six[['method','loss','brake','stop','false_sw']].round(6).to_string(index=False))
    print('equal first decisions:',shared,'/20, replay',audit['replay'])
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
if __name__=='__main__':
    if '--original' in sys.argv:print(source())
    elif '--replay' in sys.argv:print(replay())
    else:analyze()
