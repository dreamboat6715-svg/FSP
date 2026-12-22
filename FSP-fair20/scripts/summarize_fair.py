"""Paired summaries, multiplicity correction by declared comparison and diagnostic family."""
from score_run_fair import *
from collections import Counter
import summarize20 as st

DEST=OUT/'summary'
st.AUX=tuple(st.AUX)+('W_common','W_holdout','raw_history_coverage','jobs_per_episode','short_per_episode','long_per_episode')
LABELS=dict(FSP='FSP',Posterior='Posterior',OneStep='One-step',Mixed_Q='Mixed Q',Minimax='Minimax',
 FSP_FQI='FSP-FQI',OS_MCCFR='OS-MCCFR',Adaptive_FTRL='Adaptive FTRL',Nominal_Q='Nominal Q',
 Visit_FSP='Visit FSP',IUI_Rand='IUI-Rand',PLG_old='Legacy PLG',EqualMix='Equal mix',Full='Full FSP',
 Global='Global bound',Default='Default support',Reuse='Reused data',LastEval='Last evaluated',
 LastUpdate='Last updated',NoCap='No round cap',Wide='Wide range',NoZero='No zero radius',
 Original='Both removed',PriorOnly='Prior only',UniformCal='Uniform (seen)',UniformFull='Uniform (all)')
def label(m):
    return LABELS.get(m,m)

def family():
    def named(keys): return {m:label(m) for m in keys}
    def shared(keys): return {('Tuned_FSP' if m=='FSP' else 'Same_'+m):label(m) for m in keys}
    def tuned(keys): return {'Tuned_'+m:label(m) for m in keys}
    def frozen(keys): return {'Gate_'+m:label(m) for m in keys}
    return {
        'comparison':('E2',named(MAIN)),
        'comparison_neural':('E2',named(('FSP','FSP_FQI','NFSP','Mixed_Q','PPO','Visit_FSP','Nominal_Q'))),
        'comparison_reference':('E2',named(('FSP','Minimax')+EXT)),
        'shared':('E2',shared(ALL)),
        'tuned':('E2',tuned(ALL)),
        'tuned_primary':('E2',tuned(MAIN)),
        'components':('E2',{'Tuned_FSP':'Tuned FSP','FSP':'Raw FSP','PriorOnly':'Prior only',
            'UniformCal':'Uniform (seen)','UniformFull':'Uniform (all)','Fallback_FSP':'Alt. fallback'}),
        'deployment_reference':('E2',{'Tuned_FSP':'Tuned FSP',**named(('Posterior','OneStep','Minimax')+EXT[:-1])}),
        'support':('E2',{'Fallback_'+m:label(m) for m in DEVS}),
        'ablation':('E4',named(ABL)),
        'ablation_deployment':('E4',frozen(ABL))}
def supplements():
    for t in ('TierA','TierB'):
        rows=[]
        for s in range(20):
            data=read(OUT/'supplement'/t/f'seed_{s:02d}.json')
            for name,v in data['results'].items():
                rows.append(dict(index=s,seed=data['seed'],method=name,**v))
        st.write_csv(DEST/(t+'_seeds.csv'),rows)
        group=[]
        for name in dict.fromkeys(r['method'] for r in rows):
            a=[x for x in rows if x['method']==name]
            avg={k:float(np.mean([v[k] for v in a])) for k in a[0] if k not in ('seed','index','method')}
            if t=='TierB':
                avg['nontrivial_upper_fraction']=sum(x['v_hi_A']<1.-1e-12 for x in a)/20
            group.append(dict(method=name,**avg))
        st.write_csv(DEST/(t+'_means.csv'),group)

def diagnostics(raw,draws):
    effects=[]
    for m in ALL:
        before=raw['E2'][m]
        after=raw['E2']['Tuned_FSP' if m=='FSP' else 'Same_'+m]
        for k in (*st.PRIMARY,'false_switches','braking_prob'):
            sign=-1 if k=='DR' else 1
            gain=np.asarray([sign*(a[k]-b[k]) for a,b in zip(before,after)])
            fsp=np.asarray([sign*(a[k]-b[k]) for a,b in zip(raw['E2']['FSP'],raw['E2']['Tuned_FSP'])])
            effects.append(dict(method=m,metric=k,gain=float(gain.mean()),**st.describe(fsp-gain,draws)))
    st.write_csv(DEST/'difference_in_differences.csv',effects)
    rows=[]
    for s in range(20):
        for m in ABL:
            a=read(fitted('E4',s,m).with_suffix('.json'))
            r=raw['E4'][m][s]
            records=a['checkpoints']
            raw_equal=r['policy_sha256']==raw['E4']['Full'][s]['policy_sha256']
            gated_equal=raw['E4']['Gate_'+m][s]['policy_sha256']==raw['E4']['Gate_Full'][s]['policy_sha256']
            rows.append(dict(index=s,method=m,rounds=a['rounds'],raw_equal=raw_equal,gated_equal=gated_equal,
                 tabular_coverage=r['raw_history_coverage'],B=a['B'],lower_upper_gap=r['W_hi']-r['W_lo'],
                 nontrivial_upper=int(a['raw_vhi_A']<1.-1.e-12),empty=(r['raw_history_coverage']==0.),
                 first_upper=records[0]['v_hi_A'],last_upper=records[-1]['v_hi_A'],
                 distinct_upper=len({q['v_hi_A'] for q in records}),stop=a['stop']))
    st.write_csv(DEST/'selection.csv',rows)
    agg=[]
    for m in ABL:
        v=[x for x in rows if x['method']==m]
        agg.append(dict(method=m,**{k:float(np.mean([r[k] for r in v])) for k in v[0] if k not in ('index','method','stop')}))
    st.write_csv(DEST/'selection_means.csv',agg)
    for g in COMMON:
        cells=[]
        for name,seq in raw[g].items():
            for s,x in enumerate(seq):
                cells.append(dict(method=name,index=s,**x['candidate_means'],W_common=x['W_common'],
                    W_mean=x['W_mean'],selection=x['strongest_candidate'],W_holdout=x['W_holdout']))
        st.write_csv(DEST/('cross_'+g+'.csv'),cells)
    methods=[]
    for m in ALL:
        item=read(OUT/'refined'/f'{m}.json')
        seq=raw['E2']['Tuned_'+m]
        mean={k:float(np.mean([r[k] for r in seq])) for k in st.PRIMARY}
        methods.append(dict(method=m,validation_feasible=item['feasible'],validation_fpr=item['chosen']['mean']['FPR'],
             test_feasible=mean['FPR']<=.005,seeds_feasible=sum(r['FPR']<=.005 for r in seq),**mean))
    st.write_csv(DEST/'threshold.csv',methods)
    windows=[]
    for g,data in raw.items():
        for m,seq in data.items():
            a=np.asarray([x['actions'] for x in seq]).sum(0)
            total=sum(a[1:])
            windows.append(dict(group=g,method=m,wait=a[0],link1_short=a[1],link1_long=a[2],
                link2_short=a[3],link2_long=a[4],short_fraction=(a[1]+a[3])/total if total else None))
    st.write_csv(DEST/'window_counts.csv',windows)

def build():
    manifest=read(OUT/'audit.json')
    assert manifest['version']==check_seal()
    for f,sha in manifest['records'].items():
        assert sha==hashfile(HOME/f)
    DEST.mkdir(exist_ok=True)
    raw={}
    scenario_rows=[]
    for g in COMMON:
        raw[g]={}
        for m in choices(g):
            rows=[]
            for s in range(20):
                p=path('records',g,s,m)
                r=read(p)
                st.check_totals(r,g,p)
                for sc,item in r['scenarios'].items():
                    scenario_rows.append(dict(group=g,method=m,seed=s,scenario=sc,**{x:item[x] for x in
                         ('loss','FPR','DR','false_switches','braking_prob','coverage')},**{'n_'+k:v for k,v in item['counts'].items()}))
                rows.append(r)
            raw[g][m]=rows
    st.write_csv(DEST/'scenarios.csv',scenario_rows)
    draws=np.random.default_rng(st.RNG_SEED).integers(0,20,(st.BOOTSTRAPS,20))
    result=dict(version=manifest['version'],bootstraps=st.BOOTSTRAPS,experiments={})
    tables={}
    for name,(g,labels) in family().items():
        table={m:[st.numeric_row(r,m) for r in raw[g][m]] for m in labels}
        tables[name]=table
        analysis=st.analyze(table,draws)
        result['experiments'][name]=analysis
        st.METHODS[g]=labels
        reference=next(iter(labels.values()))
        if name in ('shared','tuned','tuned_primary'): reference='Calibrated FSP'
        st.plot(g,analysis['methods'],DEST/name,reference=reference)
    st.save_tables(DEST,tables,result)
    supplements()
    diagnostics(raw,draws)
    print('Finished',len(raw['E2']),len(raw['E4']),len(tables),DEST,flush=True)
if __name__=='__main__':
    build()
