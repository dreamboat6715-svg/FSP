"""Independent second-run audit and analysis. Run after final_run.py."""
from compare import (Path,json,pd,np,math,read,original,holm,infer,rankset,main_cols,
                     extra,scores,ops,common_cols,mean_table,same,digest)
dest=Path('final')
def store(data,title):data.to_csv(dest/(title+'.csv'),index=False,encoding='utf-8-sig',float_format='%.13g')
names=original+['FSP_Balance','FSP_Care','FSP_Efficient','FSP_Mixed','Rule_Fixed','FSP_Screen','FSP_Project','Rule_Prior']
learned=['FSP_Balance','FSP_Care','FSP_Mixed','FSP_Screen','FSP_Project','FSP_Efficient']
folder=Path('results/replication')
def proc():
    dest.mkdir(exist_ok=True)
    main,panel,six=read('replication',20,5600,names,10,800)
    plan=json.loads((folder/'plan.json').read_text())
    assert plan['primary']=='FSP_Balance' and plan['algorithms']==len(names)
    assert (main.groupby('method').size()==20).all()
    assert main.train_episodes[main.method.isin(learned+original[4:])].eq(8000000).all()
    assert main.train_episodes[main.method.isin(['Rule_Fixed','Rule_Prior']+original[:4])].eq(0).all()
    assert main.loc[main.method!='Cert_FSP','B_out'].eq(-1).all()
    actual=main.loc[main.method.isin(original[4:]),'train_episodes'].sum()
    assert actual==800000000
    assert main.brake.between(0,1.0000001).all() and main.false_sw.ge(0).all()
    assert main.W_hi.ge(main.W_lo).all()
    assert (panel.short+panel.long<=2.000001).all()
    assert (panel.accepted>=panel.false_sw-1e-10).all()
    same(main.d2+main.d3,main.W_est)
    # Verify all nine visible first decisions and the learned admission coefficient per seed.
    votes=[]
    for s in range(5600,5620):
        d={name:pd.read_csv(folder/f'{name}_{s}.csv') for name in names[9:]}
        for title,v in d.items():
            assert list(zip(v.flag0,v.flag1))==[(x,y) for x in range(3) for y in range(3)]
            ps=v[['p_idle','p_S0','p_S1']]
            same(ps.sum(axis=1),np.ones(9))
            assert not (ps<0).any().any()
        raw=d['FSP_Project'].pooled_vote.iloc[0]
        assert 0<=raw<=1
        for met in learned:same(d[met].pooled_vote,np.full(9,raw))
        same(d['FSP_Balance'].p_S0.iloc[3],.8*.59+.2*raw)
        same(d['FSP_Mixed'].p_S0.iloc[3:6],np.full(3,raw))
        same(d['Rule_Fixed'].p_S0.iloc[3],.595)
        same(d['FSP_Care'].p_idle.iloc[:6],np.ones(6))
        eq=np.array_equal(d['FSP_Project'].iloc[:,3:].values,d['Rule_Prior'].iloc[:,3:].values)
        votes.append(dict(seed=s,empirical=raw,admission=.8*.59+.2*raw,match_prior=eq))
    votes=pd.DataFrame(votes);store(votes,'weights')
    piv=main.pivot(index='seed',columns='method',values='W_est')
    assert ((piv.FSP_Project-piv.Rule_Prior).abs().to_numpy()[votes.match_prior.to_numpy()]<1e-9).all()
    summary=mean_table(main,main_cols+extra+['accepted'],names)
    scm=mean_table(six,common_cols,names)
    store(summary,'main');store(scm,'common')
    store(panel.groupby(['method','scenario'],as_index=False)[common_cols].mean(),'scenario')
    store(six[['method','seed']+common_cols],'common_seeds')
    merged=summary[['method','W_est','W_lo','W_hi','nominal_loss','idle_loss','idle_false_sw']].merge(
        scm[['method']+ops],on='method',validate='one_to_one')
    store(merged,'overview')
    # Pareto comparisons use raw units and prohibit cross-policy mixing.
    objectives=['W_est','W_hi','loss','brake','false_sw','stop','cool_hit','unfinished']
    pareto=[]
    for i,row in merged.iterrows():
        x=merged[objectives]-row[objectives].astype(float)
        wins=(x>1e-10)
        dom=(~wins.any(axis=1))&(x< -1e-10).any(axis=1)
        best=~(x< -1e-10).any(axis=0)
        pareto.append(dict(method=row.method,on_front=not dom.any(),
            dominated_by='|'.join(merged.loc[dom,'method']),joint_minimum=bool(best.all()),
            minimum_count=int(best.sum()),attained='|'.join(best.index[best]),
            better_than_original='|'.join(wins.columns[wins[merged.method=='Cert_FSP'].iloc[0]])))
    store(pd.DataFrame(pareto),'pareto')
    ranks=pd.concat([rankset(summary,scores+['decoy_loss','slotlock_loss','delay_loss','link2_loss','d2','d3','p95_2','p95_3','fallback_rate'],'E3'),rankset(scm,ops+['d2','d3'],'common6')])
    store(ranks,'ranks')
    targets=['FSP_Balance']+[n for n in learned if n!='FSP_Balance']
    tests=holm(pd.concat([infer(main,scores,targets,'E3'),infer(six,ops,targets,'common6')]))
    store(tests,'paired')
    x=tests[(tests.baseline=='Cert_FSP')&tests.target.eq('FSP_Balance')]
    store(x,'balance_vs_original')
    lower=main.pivot(index='seed',columns='method',values='W_lo')
    upper=main.pivot(index='seed',columns='method',values='W_hi')
    sep=[]
    for t in targets:
        for b in names:
            if b==t:continue
            diff=lower[b]-upper[t]
            sep.append(dict(target=t,other=b,separated=int((diff>0).sum()),mean_margin=diff.mean()))
    store(pd.DataFrame(sep),'separation')
    # A new evaluation bound, conditional on correctness of both ORLC sides, with a
    # common lower bound on the game value taken ONLY from the native training run.
    ref=pd.read_csv(folder/'reference.csv').set_index('seed')
    same(ref['mean']-ref.low,np.full(20,42*np.sqrt(np.log(800/.0125)/300000)))
    tr=main[main.method.eq('Cert_FSP')].set_index('seed')
    same(tr.B_out,42*(tr.train_hiD+tr.train_hiA-1))
    same(tr.B_out_over_Jmax,tr.B_out/180)
    ext=main[['method','seed','W_hi']].copy()
    ext["value_lower_total"]=159-42*ext.seed.map(tr.train_hiD)
    ext["defense_upper_total"]=ext.W_hi+ext.seed.map(ref.low)
    ext["external_gap"]=ext.defense_upper_total-ext.value_lower_total
    assert ext.external_gap.ge(-1e-9).all() and ext.defense_upper_total.le(159+1e-9).all()
    store(ext,'external_bounds')
    store(ext.groupby('method',as_index=False).agg(mean=('external_gap','mean'),largest=('external_gap','max'),within_8_4=('external_gap',lambda x:int((x<=8.4).sum()))),'external_summary')
    assert len(tests)==len(learned)*16*(len(scores)+len(ops))
    audit=dict(complete=True,selected_before_running=plan['primary'],training_seeds='5600-5619',n_seeds=20,methods=17,
        total_unique_train_runs=100,training_episodes=int(actual),deployments=len(main),common_panel_rows=len(panel),
        upper_episodes=len(main)*600000,lower_episodes=len(main)*10*30000,idle_episodes=len(main)*30000,
        independent_reference=20*150000,common_episodes_per_method=int(six.N.sum()*6/len(names)),
        compared_tests=len(tests),equal_first_actions=int(votes.match_prior.sum()),all_seeds_have_native_certificate=bool((tr.B_out>0).all()),
        objectives=objectives,joint_optima=[r['method'] for r in pareto if r['joint_minimum']],
        original_train_cert=float(tr.B_out.mean()),new_train_cert_transferred=False,all_raw_hashes_checked=True,
        mean_vote=float(votes.empirical.mean()),mean_gate=float(votes.admission.mean()),
        files={p.name:digest(p) for p in sorted(dest.glob('*.csv'))})
    (dest/'verified.json').write_text(json.dumps(audit,indent=2))
    print(merged[['method','W_est','W_hi','loss','brake','false_sw','stop','cool_hit','unfinished']].round(6).to_string(index=False))
    print(x[['panel','metric','delta','ci_lo','ci_hi','wins','ties','holm']].round(6).to_string(index=False))
    print('Equal first actions of projection and prior',votes.match_prior.sum())
if __name__=='__main__':proc()
