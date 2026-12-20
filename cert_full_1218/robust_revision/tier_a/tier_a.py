"""Check previously frozen Tier A aggregates only. No new trajectories or policies."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[name]="1"
from pathlib import Path
import hashlib
import json
if not __debug__:
    raise RuntimeError('Run without -O so that archive checks remain active.')
import numpy as np
import pandas as pd
from scipy.stats import beta

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ARCH=ROOT/'results'/'tierA'
GROUPS=[('Cert_FSP',0.05),('Cert_FSP',0.2),('B6_FSP_Q',0.0),('B7_OS_MCCFR',0.0)]
# The original solver uses a different stream per group even for equal seed IDs.
STREAMS=[80,81,82,83]
KEY=['method','delta','seed']
SEEDS=list(range(1000,1100))
KNOTS=[*range(20000,200001,20000),*range(300000,1000001,100000),1500000,2000000]
R=20000
BOOT_SEED=20261219
SERIAL_TOL=1.e-8
OUTPUTS=[]
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def table(name,data):
    path=HERE/(name+'.csv')
    pd.DataFrame(data).to_csv(path,index=False,encoding='utf-8-sig',float_format='%.14g')
    OUTPUTS.append(path)
def require_equal(a,b,tol=1.e-12):
    np.testing.assert_allclose(a,b,rtol=0.,atol=tol)
def binom_band(success,n):
    """Exact two-sided 95% CP interval and one-sided 95% lower coverage limit."""
    lower=0. if success==0 else beta.ppf(.025,success,n-success+1)
    upper=1. if success==n else beta.ppf(.975,success+1,n-success)
    one=0. if success==0 else beta.ppf(.05,success,n-success+1)
    return dict(covered_seeds=int(success),seeds=n,coverage=success/n,
                cp95_lo=lower,cp95_hi=upper,cp95_lower_one_sided=one,
                failure95_upper_one_sided=1.-one)
def add_est(row,label,value,boot):
    lo,hi=np.quantile(boot,[.025,.975])
    row.update({label+'_mean':value,label+'_lo':lo,label+'_hi':hi})
def run():
    OUTPUTS.clear()
    paths=[ARCH/f for f in ('lp_summary.json','lp_val.txt','tierA_endpoints.csv','tierA_curves.csv')]
    paths.append(ROOT/'results'/'summary_tierA.csv')
    ref=json.loads(paths[0].read_text(encoding='utf8'))
    require_equal(float(paths[1].read_text()),ref['V_star_norm'])
    require_equal(117.+42.*ref['V_star_norm'],ref['J_star'])
    require_equal(ref['J_star']-ref['J0_base'],ref['W_star_net'])
    assert 0<=ref['duality_gap']<1e-8
    opt=ref['W_star_net']
    e=pd.read_csv(paths[2]).sort_values(KEY).reset_index(drop=True)
    c=pd.read_csv(paths[3]).sort_values(KEY+['episodes']).reset_index(drop=True)
    old=pd.read_csv(paths[4]).set_index(['method','delta'])
    assert not old.index.has_duplicates and set(old.index)==set(GROUPS)
    for frame,n,keys in [(e,400,KEY),(c,8000,KEY+['episodes'])]:
        assert len(frame)==n and not frame.duplicated(keys).any()
        assert np.isfinite(frame.drop(columns='method').values).all()
        assert set(frame.groupby(KEY[:2]).groups)==set(GROUPS)
        assert set(frame.seed)==set(SEEDS)
        assert (frame.exact_gap>=frame.def_regret-SERIAL_TOL).all()
        assert (frame.def_regret>=-SERIAL_TOL).all()
        assert frame.loc[frame.method!='Cert_FSP','B_out'].eq(-1).all()
        assert frame.loc[frame.method=='Cert_FSP','B_out'].ge(0).all()
    assert e.episodes.eq(KNOTS[-1]).all() and e.episodes.sum()==800000000
    assert c.groupby(KEY,sort=False).episodes.apply(lambda s:s.tolist()==KNOTS).all()
    closed=c[c.episodes.eq(KNOTS[-1])].reset_index(drop=True)
    pd.testing.assert_frame_equal(closed,e[closed.columns],check_exact=True)
    resid=np.abs(e.worst_net_loss-e.def_regret-opt)
    assert resid.max()<SERIAL_TOL
    ce=e.method.eq('Cert_FSP')
    cc=c.method.eq('Cert_FSP')
    assert e.violated_any.isin([0,1]).all()
    assert (e.loc[ce,'violated_any'].eq(1)==(e.loc[ce,'min_margin']< -1e-9)).all()
    # The source min_margin mixes multiple normalized inequalities. It is not B_out - gap.
    assert (c[cc].groupby(KEY).B_out.diff().fillna(0.)<=SERIAL_TOL).all()
    c['implied_worst']=c.def_regret+opt
    c['B_out']=c.B_out.where(cc)
    c['slack']=c.B_out-c.exact_gap
    c['covered']=c.slack.ge(-SERIAL_TOL).where(cc).astype('Int64')
    assert c.covered.equals(c.slack.ge(0.).where(cc).astype('Int64'))
    counts=c[cc].groupby(KEY).agg(
        checks=('episodes','size'),checks_covered=('covered','sum'),smallest_slack=('slack','min'),
        last_covered=('covered','last')).reset_index()
    e['loss_identity_residual']=resid
    e=e.merge(counts,on=KEY,how='left',validate='one_to_one')
    ce=e.method.eq('Cert_FSP')
    for name in ('B_out','min_margin','violated_any'):
        e[name]=e[name].where(ce)
    e['all_checks_covered']=e.checks_covered.eq(e.checks).where(ce).astype('Int64')
    e['endpoint_slack']=e.B_out-e.exact_gap
    assert not ((e.violated_any==0)&(e.all_checks_covered==0)).any()
    assert not e.loc[~ce,'last_covered'].notna().any()
    table('seed_audit',e)
    table('checkpoint_audit',c)
    summary=[];curves=[];cover=[];bootvals={};finalmeans={}
    for g,stream in zip(GROUPS,STREAMS):
        m,d=g
        qc=c[(c.method==m)&(c.delta==d)].sort_values(['seed','episodes'])
        qe=e[(e.method==m)&(e.delta==d)].sort_values('seed')
        assert qe.seed.tolist()==SEEDS and len(qc)==2000
        refrow=old.loc[g]
        assert refrow.seeds==len(qe)
        require_equal(refrow.exact_gap_mean,qe.exact_gap.mean())
        require_equal(refrow.exact_gap_std,qe.exact_gap.std(ddof=1))
        require_equal(refrow.def_regret_mean,qe.def_regret.mean())
        require_equal(refrow.worst_net_loss_mean,qe.worst_net_loss.mean())
        has_cert=(m=='Cert_FSP')
        n=len(qe)
        if has_cert:
            require_equal(refrow.B_out_mean,qe.B_out.mean())
            require_equal(refrow.B_out_over_gap,(qe.B_out/qe.exact_gap).mean())
            require_equal(refrow.min_margin_overall,qe.min_margin.min())
            assert qe.violated_any.sum()==refrow.violations
            require_equal(refrow.violation_rate,qe.violated_any.mean())
            for kind,success in [('endpoint',qe.last_covered.sum()),
                                 ('entire_saved_curve',qe.all_checks_covered.sum()),
                                 ('original_training_audit_flag',n-qe.violated_any.sum())]:
                row={'method':m,'delta':d,'scope':kind,'nominal':1-d,**binom_band(int(success),n)}
                if kind=='original_training_audit_flag':
                    require_equal(row['failure95_upper_one_sided'],refrow.cp_95_upper)
                cover.append(row)
        else:
            assert pd.isna(refrow.B_out_mean) and pd.isna(refrow.B_out_over_gap)
        # Independent resampling across solver streams. A row carries the full seed trajectory.
        rng=np.random.default_rng(np.random.SeedSequence([BOOT_SEED,stream]))
        weights=rng.multinomial(n,np.ones(n)/n,size=R).astype(float)/n
        gap=qc.exact_gap.to_numpy().reshape(n,-1)
        dr=qc.def_regret.to_numpy().reshape(n,-1)
        arr={'gap':gap,'regret':dr,'worst':dr+opt}
        if has_cert:arr['B_out']=qc.B_out.to_numpy().reshape(n,-1)
        avg={k:v.mean(axis=0) for k,v in arr.items()}
        boots={k:weights@v for k,v in arr.items()}
        bootvals[g]={k:v[:,-1] for k,v in boots.items()}
        finalmeans[g]={k:v[-1] for k,v in avg.items()}
        certsuccess=qc.covered.to_numpy(dtype=float,na_value=np.nan).reshape(n,-1)
        for j,k in enumerate(KNOTS):
            row=dict(method=m,delta=d,episodes=k,n=n)
            for col in arr:add_est(row,col,avg[col][j],boots[col][:,j])
            if has_cert:
                row['covered_at_knot']=int(certsuccess[:,j].sum())
                row['min_slack_at_knot']=float((arr['B_out'][:,j]-gap[:,j]).min())
            curves.append(row)
        end=dict(row)
        end['archived_worst_mean']=qe.worst_net_loss.mean()
        end['total_episodes']=qe.episodes.sum()
        end['mean_gap_change_from_first_knot']=avg['gap'][-1]-avg['gap'][0]
        end['nonmonotone_gap_seeds']=int((np.diff(gap,axis=1)>SERIAL_TOL).any(axis=1).sum())
        if has_cert:
            ratio=(qe.B_out/qe.exact_gap).to_numpy()
            add_est(end,'seed_ratio',ratio.mean(),weights@ratio)
            end['ratio_of_means']=qe.B_out.mean()/qe.exact_gap.mean()
            end['verified_checkpoints']=len(qc)
            end['all_checks_covered_seeds']=int(qe.all_checks_covered.sum())
        summary.append(end)
    table('convergence',curves)
    table('endpoints',summary)
    table('coverage',cover)
    cmp=[]
    for g in GROUPS[:2]:
        for h in GROUPS[2:]:
            for k in ('gap','regret','worst'):
                diff=finalmeans[g][k]-finalmeans[h][k]
                samples=bootvals[g][k]-bootvals[h][k]
                row=dict(target=g[0],delta=g[1],comparison=h[0],metric=k)
                add_est(row,'difference',diff,samples)
                cmp.append(row)
    table('contrasts',cmp)
    record=dict(status='passed',scope='archived numerical summaries only',new_simulator_episodes=0,
                frozen_value=opt,lp_duality_gap=ref['duality_gap'],input_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                seeds_per_method=100,first_seed=1000,last_seed=1099,distinct_groups=4,
                episodes_per_run=int(e.episodes.min()),total_archived_episodes=int(e.episodes.sum()),
                total_endpoints=len(e),total_checkpoints=len(c),certified_endpoints=int(ce.sum()),
                certified_checkpoints=int(cc.sum()),certified_checkpoints_covered=int(c.covered.sum()),
                max_absolute_loss_identity_residual=float(resid.max()),min_certificate_slack=float(c.slack.min()),
                source_flag_comparison_tolerance=1e-9,archived_csv_tolerance=SERIAL_TOL,
                terminal_records_match=True,summary_fields_matched=True,bootstrap_seed=BOOT_SEED,bootstrap_draws=R,
                seed_group_streams=STREAMS,shared_flows_between_methods=False,
                actual_strategy_snapshots_present=False,certificates_rederived=False,
                tables={x.name:sha(x) for x in OUTPUTS})
    (HERE/'verified.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    print(pd.DataFrame(summary).round(7).to_string(index=False))
    print(pd.DataFrame(cover).round(8).to_string(index=False))
    print('Archive audit passed.')
if __name__=='__main__':
    run()
