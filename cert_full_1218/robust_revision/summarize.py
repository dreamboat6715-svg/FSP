"""Predeclared paired comparison of native Cert-FSP. No policy search or policy ranking by averaged scripts."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import math,sys,json,re,hashlib,tempfile
from pathlib import Path
from experiment import root,sha,data_spec,sources,instrument,panels,methods
import numpy as np,pandas as pd
from scipy.stats import binomtest
data=root/'results'
dest=root/'tables'
key=['seed','method']
main='Cert_FSP'
primary=methods[:9]
aux=methods[9:]
def close(x,y,eps=1e-8):
    np.testing.assert_allclose(np.asarray(x),np.asarray(y),rtol=0,atol=eps)
def export(v,name):
    v.to_csv(dest/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.14g')
def protocol():
    plan=json.loads((data/'protocol.json').read_text())
    for k,v in json.loads(json.dumps(data_spec())).items():assert plan[k]==v,k
    # Check the entire generated set with the line endings of its original build host.
    generated=sources()
    def digests(eol):
        return {k:hashlib.sha256(s.replace('\n',eol).encode('utf8')).hexdigest() for k,s in generated.items()}
    assert plan['compiled'] in (digests('\r\n'),digests('\n')),'Generated sources do not match the recorded build'
    assert plan['M']>=plan['seeds']*len(panels)*len(methods)*2
    assert set(plan['train_only']).isdisjoint(plan['heldout'])
    assert set(plan['heldout']+plan['train_only']+plan['separate']+[plan['idle']])==set(range(7))
    check=json.loads((root/'observer_check.json').read_text())
    assert check['original_equal'] and check['array_audit_equal'] and check['replays']==112000
    return plan
def weights(index):
    return np.random.default_rng(19572+index).integers(0,20,(20000,20))
def interval(x,w):
    x=np.asarray(x,dtype=float)
    assert x.shape==(20,)
    assert np.isfinite(x).all()
    return np.quantile(x[w].mean(axis=1),[.025,.975])
def holm(d):
    assert d.p.between(0,1).all()
    s=np.argsort(d.p.to_numpy(),kind='stable')
    v=np.minimum(1.,np.maximum.accumulate(d.p.to_numpy()[s]*np.arange(len(d),0,-1)))
    d['p_holm']=v[np.argsort(s)]
    return d
def paired(frame,m,label,panel,w,faster=True):
    pivot=frame.pivot(index='seed',columns='method',values=m).sort_index()
    x=pivot[main]-pivot[label]
    lo,hi=interval(x,w)
    win=int(((x if faster else -x)<-1.e-10).sum())
    loss=int(((x if faster else -x)>1.e-10).sum())
    p=binomtest(win,win+loss,.5).pvalue if win+loss else 1.
    return dict(panel=panel,metric=m,reference=label,delta=x.mean(),ci_low=lo,ci_high=hi,
        wins=win,ties=20-win-loss,losses=loss,p=p)
def rates(g):
    assert g.N.eq(60000).all()
    cols='harm attempted alarm timely effective evidence alerts invalid returned blocked timely_count unmatched timely_accepted late_only alarm_without_harm'.split()
    assert (g[cols]>=0).all().all() and (g[cols]%1==0).all().all()
    for a,b in [('timely_accepted','timely'),('timely','effective'),('effective','alarm'),('effective','evidence'),
                ('evidence','harm'),('harm','attempted'),('attempted','N'),('alarm','N'),('alarm','alerts'),
                ('timely','timely_count'),('blocked','alerts'),('alarm_without_harm','alarm')]:
        assert (g[a]<=g[b]).all(),(a,b)
    close(g.alerts,g.timely_count+g.unmatched+g.late_only)
    close(g.returned,g.actions*g.N,1.e-6)
    close(g.alerts,g.accepted*g.N+g.blocked,1.e-6)
    assert (g.invalid+g.alerts<=g.returned).all() and (g.alarm_without_harm<=g.N-g.harm).all()
    assert (g.false_sw<=g.accepted+1.e-9).all()
    for a,b,k in [('timely','harm','detection'),('effective','harm','evidence_recall'),
                  ('timely_accepted','harm','timely_action'),('alarm','N','alarm_rate'),
                  ('timely','N','timely_per_episode'),('harm','N','harm_share'),
                  ('alarm_without_harm','N','unaffected_alarm_share')]:
        g[k]=g[a]/g[b].replace(0,np.nan)
    return g
def read(panel,nt,bins,start,plan):
    f=data/panel
    ok=json.loads((f/'ok.json').read_text())
    assert set(ok)=={'raw.csv','rounds.csv','reference.csv','common.csv','worst.csv'}
    for n,h in ok.items():assert sha(f/n)==h
    log=(f/'progress.log').read_text()
    for s in (f'T={nt} ','seeds=20 train_budget=8000000','eval_hi=1200000 eval_lo=60000'):assert s in log
    for phase,total in [('train',120),('eval',220)]:
        assert list(map(int,re.findall('^'+phase+r' (\d+)/'+str(total),log,re.M)))==list(range(1,total+1))
    def table(name,ids):
        df=pd.read_csv(f/(name+'.csv')).sort_values(ids).reset_index(drop=True)
        assert not df.duplicated(ids).any()
        assert np.isfinite(df.select_dtypes('number')).all().all()
        assert set(df.seed)==set(range(start,start+20))
        if 'method' in ids:assert df.groupby('seed').method.nunique().eq(11).all() and set(df.method)==set(methods)
        return df
    a=table('raw',key);c=table('common',key+['scenario']);v=table('worst',key)
    r=table('reference',['seed']);curve=table('rounds',['seed','round'])
    assert len(a)==len(v)==220 and len(c)==1540 and len(r)==20
    assert set(c.scenario)==set(range(7)) and c.groupby(key).size().eq(7).all()
    assert a[key].equals(v[key]) and r.n.eq(plan['reference']).all()
    trained=a[a.method.isin(methods[4:10])]
    assert len(trained)==120 and trained.train_episodes.eq(8000000).all()
    assert a[a.method.isin(methods[:4])].train_episodes.eq(0).all()
    assert a.loc[a.method!=main,'B_out'].eq(-1).all()
    assert a.W_hi.ge(a.W_lo-1e-9).all()
    assert (curve.episodes<=8000000).all() and (curve.histD>=1).all()
    cert=a[a.method==main].set_index('seed')
    close(cert.B_out,42*(cert.train_hiA+cert.train_hiD-1))
    close(cert.B_out_over_Jmax,cert.B_out/180)
    close(curve.B_out,42*(curve.hiD_min+curve.hiA_min-1),1e-6)
    close(a.d2+a.d3,a.W_est)
    assert a.worst_attacker.eq('withheld').all()
    assert (a.W_est.values>=c[c.scenario<6].groupby(key).loss.max().values-1e-9).all()
    close(c.loss,c.d2+c.d3)
    close(c.actions,c.short+c.long)
    close(a.script_mean_loss,c[c.scenario<6].groupby(key).loss.mean())
    close(a.idle_loss,c[c.scenario==6].loss)
    close(a.idle_false_sw,c[c.scenario==6].false_sw)
    close(a.nominal_loss,c[c.scenario==0].loss)
    for col in ['def_actions','accepted','false_sw']:v[{'def_actions':'actions'}.get(col,col)]=a[col]
    c=rates(c);v=rates(v)
    clean=c[c.scenario==6]
    assert clean.harm.eq(0).all() and clean.attempted.eq(0).all() and clean.detection.isna().all()
    assert c[c.method==methods[0]].alerts.eq(0).all()
    assert (c.returned<=c.N*(nt-2)).all()
    # Same family and split for both sample-size radii. The nominal gain is analytic, not a second learned run.
    alpha=plan['alpha'];M=plan['M']
    lr=lambda n:84*math.sqrt(math.log(M*plan['k']/(alpha*.5))/(2*n))
    rr=lambda n:42*math.sqrt(math.log(M/(alpha*.25))/(2*n))
    close(r['mean']-r.low,rr(300000))
    close(a.W_est-a.W_lo,lr(60000))
    a['upper_value']=a.W_hi+a.seed.map(r.set_index('seed').low)
    a['upper_value_prefix']=117+42*v.prefix
    assert (a.upper_value<=a.upper_value_prefix+1e-8).all()
    a['upper_gain']=a.upper_value_prefix-a.upper_value
    a['width']=a.W_hi-a.W_lo
    a['W_est_rank']=a[a.method.isin(primary)].groupby('seed').W_est.rank(method='min')
    a['idle_fpr']=clean.alarm_rate.to_numpy()
    a['worst_harm_share']=v.harm_share
    a['worst_timely_detection']=v.detection
    a['worst_timely_action']=v.timely_action
    a['worst_alert_rate']=v.alarm_rate
    a['worst_unmatched_alerts']=v.unmatched/v.N
    a['prefix_upper_raw']=v.prefix
    a['panel']=panel;c['panel']=panel;curve['panel']=panel
    curve['histD']=curve.histD.astype(int)
    terminal=[]
    for seed,g in curve.groupby('seed'):
        z=cert.loc[seed];last=g.iloc[-1]
        assert g['round'].tolist()==list(range(1,int(z.rounds)+1))
        assert g.episodes.is_monotonic_increasing and (g.B_out.diff().dropna()<=1.e-8).all()
        assert (g.selected_round<=g['round']).all() and g.selected_round.is_monotonic_increasing
        assert z.B_out<=last.B_out+1e-8 and z.selected_round<=z.rounds and z.selected_round>=1
        assert 0<=z.train_episodes-last.episodes<6000
        if last.episodes==z.train_episodes:
            close(z.B_out,last.B_out)
            assert int(last.selected_round)==int(z.selected_round)
        for n in range(500000,8000001,500000):
            back=g[g.episodes<=n].iloc[-1]
            is_end=n==8000000
            terminal.append(dict(panel=panel,seed=seed,budget=n,
                actual=n if is_end else back.episodes,B_out=z.B_out if is_end else back.B_out,
                round=int(z.rounds if is_end else back['round']),selected=int(z.selected_round if is_end else back.selected_round)))
    a['last_histD']=a.seed.map(curve.groupby('seed').histD.last()).where(a.method==main)
    info=dict(panel=panel,T=nt,L=bins,seeds=20,independent_fits=len(trained),train_episodes=int(trained.train_episodes.sum()),
        deployments=len(a),upper=len(a)*plan['high'],lower=len(a)*plan['lower']*10,idle=len(a)*plan['lower'],
        reference=20*plan['reference'],raw_rows=len(c),n_rounds=len(curve),
        lower_radius_before=lr(30000),lower_radius_after=lr(60000),base_radius_before=rr(150000),base_radius_after=rr(300000),
        certified_rows=int((a.B_out>=0).sum()),last_vs_selected_different=int((cert.selected_round!=cert.rounds).sum()))
    return a,c,curve,pd.DataFrame(terminal),info

def fixed(c,ids):
    out=[]
    counts='N harm attempted alarm timely effective evidence alerts invalid returned blocked timely_count unmatched timely_accepted late_only alarm_without_harm'.split()
    for coords,g in c.groupby(ids,sort=False):
        assert isinstance(coords,tuple)
        row=dict(zip(ids,coords))
        row.update({k:g[k].sum() for k in counts})
        row.update({k:g[k].mean() for k in ['loss','brake','stop','false_sw','cool_hit','accepted','actions','short','long','fallback']})
        row.update({'exposed_cells':int(g.harm.gt(0).sum()),'total_cells':len(g),'macro_detection':g.detection.mean(),
            'harm_share':row['harm']/row['N'],'timely_per_episode':row['timely']/row['N'],
            'alarm_rate':row['alarm']/row['N'],'unmatched_per_episode':row['unmatched']/row['N']})
        for n,d,k in [('timely','harm','detection'),('effective','harm','evidence_recall'),
                      ('timely_accepted','harm','timely_action'),('unmatched','alerts','unmatched_fraction')]:
            row[k]=row[n]/row[d] if row[d] else np.nan
        den=row['N']-row['harm']
        row['unaffected_alarm_rate']=row['alarm_without_harm']/den if den else np.nan
        out.append(row)
    return pd.DataFrame(out)

def aggregate(frame,panel,w,metrics):
    rows=[]
    for m in methods:
        x=frame[frame.method==m].sort_values('seed')
        if not len(x):continue
        assert x.seed.nunique()==len(x)==20
        row=dict(panel=panel,method=m,seeds=len(x))
        for k in metrics:
            row[k]=x[k].mean()
            if k in ['W_est','idle_fpr','B_out','loss','detection','false_sw','brake','timely_action','timely_per_episode','harm_share']:
                row[k+'_n']=int(x[k].count())
                row[k+'_low'],row[k+'_high']=interval(x[k],w) if x[k].notna().all() else (np.nan,np.nan)
        rows.append(row)
    return pd.DataFrame(rows)

def summarize(partial=False):
    assert __debug__
    plan=protocol()
    tabs={}
    def add(k,df):tabs.setdefault(k,[]).append(df)
    for i,(panel,nt,bins,start) in enumerate(panels):
        if partial and not (data/panel/'ok.json').exists():continue
        w=weights(i)
        a,c,curve,checkpoint,info=read(panel,nt,bins,start,plan)
        for k in ('B_out','B_out_over_Jmax','train_hiA','train_hiD'):
            a.loc[a.method!=main,k]=np.nan
        a['training_charged']=a.train_episodes.where(a.method!=aux[1],0)
        a['in_primary']=a.method.isin(primary)
        add('budget',pd.DataFrame([info]))
        add('deployment',a)
        certrows=a[a.method==main].set_index('seed')
        lastrows=a[a.method==aux[1]].set_index('seed')
        tied=certrows.selected_round.eq(certrows.rounds)
        assert lastrows.selected_round.eq(certrows.rounds).all()
        for field in ['W_est','W_lo','W_hi','idle_fpr','false_sw','brake','script_mean_loss']:
            close(certrows.loc[tied,field],lastrows.loc[tied,field])
        add('certificate_diagnostics',pd.DataFrame([dict(panel=panel,seed_count=len(certrows),
             hiD=certrows.train_hiD.mean(),hiA=certrows.train_hiA.mean(),
             hiA_at_one=int(certrows.train_hiA.eq(1).sum()),hiD_at_one=int(certrows.train_hiD.eq(1).sum()),
             B_out=certrows.B_out.mean(),fraction_of_span=certrows.B_out.mean()/42.,
             table_rows=certrows.table_rows.mean(),fallback_at_worst=certrows.fallback_rate.mean(),
             last_selected=int(tied.sum()),rounds=certrows.rounds.mean(),
             selected_round=certrows.selected_round.mean(),upper_gain=certrows.upper_gain.mean())]))
        s=fixed(c,['panel','method','scenario'])
        assert len(s)==77 and s.total_cells.eq(20).all()
        s['role']=s.scenario.map({**{k:'held-out' for k in plan['heldout']},**{k:'training-set' for k in plan['train_only']},2:'separate',6:'idle'})
        s.loc[(s.method==methods[5]) & (s.scenario!=6),'role']='in-domain'
        add('scenarios',s)
        add('scenario_2',s[s.scenario==2])
        add('idle',s[s.scenario==6])
        metrics=['W_est','W_lo','W_hi','width','upper_gain','B_out','rounds','selected_round','table_rows','last_histD',
                 'idle_fpr','idle_false_sw','false_sw','brake','worst_harm_share','worst_timely_detection',
                 'worst_timely_action','worst_alert_rate','worst_unmatched_alerts','fallback_rate']
        x=aggregate(a,panel,w,metrics)
        x['rank']=x.W_est.where(x.method.isin(primary)).rank(method='min')
        add('primary',x[x.method.isin(primary)].sort_values('rank'))
        add('controls',x[~x.method.isin(primary)])
        evalrows=a.set_index(key).sort_index()
        for m in methods[:8]:
            row=paired(a,'W_est',m,panel,w)
            f=evalrows.xs(main,level=1);b=evalrows.xs(m,level=1)
            row['separated_better']=n1=int((f.W_hi<b.W_lo).sum())
            row['separated_worse']=n2=int((b.W_hi<f.W_lo).sum())
            row['overlap']=20-n1-n2
            add('paired',pd.DataFrame([row]))
        keep=c.scenario.isin(plan['heldout']) & ~c.method.isin(plan['excluded_from_holdout'])
        h=fixed(c[keep],['panel','seed','method']).merge(a[key+['W_est','idle_fpr','idle_false_sw']],on=key,validate='1:1')
        assert len(h)==200 and h.total_cells.eq(2).all()
        add('heldout_seed',h)
        hm=['loss','idle_fpr','detection','harm_share','timely_per_episode','macro_detection','evidence_recall','timely_action',
            'false_sw','idle_false_sw','brake','alarm_rate','unmatched_per_episode','fallback','W_est']
        hh=aggregate(h,panel,w,hm)
        for field in ['N','harm','timely','exposed_cells','total_cells','unmatched','timely_accepted']:
            hh[field]=hh.method.map(h.groupby('method')[field].sum())
        hh['pooled_detection']=hh.timely/hh.harm.replace(0,np.nan)
        add('heldout',hh)
        for m,lab in [(aux[1],'selection'),(aux[0],'restricted-mixture')]:
            for k in ['W_est','loss','idle_fpr','detection','timely_action','timely_per_episode','harm_share','false_sw','brake']:
                if h.loc[h.method.isin([m,main]),k].notna().all():
                    z=paired(h,k,m,panel,w,k not in ['detection','timely_action','timely_per_episode'])
                    z.pop('p')
                    if k=='harm_share':z.update(wins=np.nan,ties=np.nan,losses=np.nan)
                    add(lab,pd.DataFrame([z]))
        checkpoints=[]
        for n,g in checkpoint.groupby('budget'):
            assert len(g)==20 and (g.actual<=n).all()
            low,high=interval(g.B_out,w)
            checkpoints.append(dict(panel=panel,budget=n,actual=g.actual.mean(),round=g['round'].mean(),
                 B_out=g.B_out.mean(),ci_low=low,ci_high=high,selected=g.selected.mean()))
        add('trajectory',checkpoint)
        add('convergence',pd.DataFrame(checkpoints))
        print(panel,'verified, rounds:',len(curve),flush=True)
    if not tabs:raise ValueError('No complete panel')
    dest.mkdir(exist_ok=True)
    out={n:pd.concat(d,ignore_index=True) for n,d in tabs.items()}
    if not partial:
        assert len(out['paired'])==32
        holm(out['paired'])
        assert out['budget'].train_episodes.sum()==out['deployment'].training_charged.sum()==3840000000
        assert out['budget'][['upper','lower','idle','reference']].sum().sum()==1660800000
        view=out['primary'].query('method == @main').copy()
        best=out['primary'][out['primary']['rank']==1].groupby('panel')
        view['top_method']=view.panel.map(best.method.agg(' + '.join))
        view['top_est']=view.panel.map(best.W_est.min())
        view['excess_est']=view.W_est-view.top_est
        for name,field in [('loss','test_loss'),('detection','test_detection'),('false_sw','test_false_sw'),
                           ('brake','test_brake'),('harm_share','test_exposure')]:
            view[field]=view.panel.map(out['heldout'].query('method == @main').set_index('panel')[name])
        view['last_delta']=view.panel.map(out['selection'].query("metric == 'W_est'").set_index('panel').delta)
        out['scales']=view[['panel','seeds','rank','W_est','W_est_low','W_est_high','W_lo','W_hi','width','upper_gain',
                            'top_method','top_est','excess_est','B_out','rounds','selected_round','last_histD','table_rows',
                            'last_delta','idle_fpr','test_loss','test_detection','test_exposure','test_false_sw','test_brake']]
        for n,d in out.items():export(d,n)
    return out
if __name__=='__main__':
    assert sys.argv[1:] in ([],['--partial'])
    s=summarize('--partial' in sys.argv)
    print(s['primary'][['panel','method','rank','W_est','W_lo','W_hi','B_out','width']].round(4).to_string(index=False))
