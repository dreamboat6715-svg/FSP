"""Numerical contracts for the separate 20-seed run. No use of actual test scores."""
import numpy as np
from cbtc_fsp.fair_common import TabularPolicy,defender_histories,canonical_table
from cbtc_fsp.mixfair import solve_matrix,behavioral
from cbtc_fsp.refine_fair import extended_grid,deploy_refined
from cbtc_fsp import score_fair as sf
from cbtc_fsp.fair_spec import put,save_model,read,digest,train_sources

def test_history_and_masks():
    h=defender_histories()
    assert len(h)==4565 and list(h.values()).count(31)==3636
    for k,v in h.items():
        if len(k)==1: continue
        assert (1<<k[-2]) & h[k[:-2]]
        assert (v==1)==(k[-2] in (2,4))
    for opt in list(extended_grid())[::17]:
        d=deploy_refined(None,opt,prior=True)
        e=deploy_refined(None,opt,fill=True,uniform=True)
        for model in (d,e):
            v=np.stack(list(model.table.values()))
            assert len(model.table)==4565 and v.min()>=0. and np.allclose(v.sum(1),1.)
            assert all(model.table[k][0]==1 for k,m in h.items() if m==1)
    blank=TabularPolicy(5)
    partial=deploy_refined(blank,opt,uniform=True,fill=False)
    assert not any(h[k]==31 for k in partial.table)

def test_minimax_and_per_episode_mixing():
    w,z=solve_matrix([[2.,0.],[0.,1.]])
    assert abs(z-2./3)<1e-9 and np.allclose(w,[1./3,2./3])
    h=defender_histories()
    rng=np.random.default_rng(661)
    bank=[]
    for _ in w:
        pol=TabularPolicy(5)
        pol.table={k:rng.dirichlet(np.ones(5)) for k,m in h.items() if m==31}
        bank.append(canonical_table(pol))
    mix=behavioral(bank,w)
    def reach(p,k):
        prob=1.
        for j in range(1,len(k),2):
            prob*=p.table[k[:j]][k[j]]
        return p.table[k]*prob
    for k in h:
        assert np.max(np.abs(reach(mix,k)-sum(x*reach(p,k) for x,p in zip(w,bank))))<1e-10

def test_budget_and_seed_blocks():
    assert sum(len(sf.choices(g)) for g in sf.COMMON)<=sf.MAX_ROWS
    intervals=[]
    for g in sf.COMMON:
        assert len(sf.choices(g))==len(set(sf.choices(g)))
        n=sf.BUDGET[g][-1]
        for s in range(20):
            for test in (False,True):
                seed=sf.test_seeds(g,s,n,test)
                assert np.all(np.diff(seed)==1)
                intervals.append((seed[0],seed[-1]))
    assert all(x[1]<y[0] for x,y in zip(sorted(intervals),sorted(intervals)[1:]))
    assert abs(sf.UP*20*sf.MAX_ROWS+sf.LOW*20*sf.MAX_ROWS*sf.MAX_CANDIDATES+.01-.05)<1e-10

def test_evaluation_file_roundtrip(tmp_path,monkeypatch):
    # Fixture under a different root with synthetic policies. The real scorers
    # run a tiny number of draws and are never pointed to production output.
    out=tmp_path/'test'
    for k,v in dict(OUT=out,ROOT=tmp_path,LOCK=tmp_path/'sealed.json',version=lambda:'test',
                    BUDGET={'E2':(100,150,20)},COMMON={'E2':('FSP',)},
                    fitted=lambda g,s,m:out/(m+'.npz'),
                    test_seeds=lambda g,s,n,holdout=False:np.arange(20200+n*holdout,20200+n*(1+holdout))).items():
        monkeypatch.setattr(sf,k,v)
    put(sf.LOCK,{'options':{'FSP':next(extended_grid())}})
    put(tmp_path/'calibration.json',{'post':[[0.,.5],[0.,.5]],'hp':[.2,.5,1.,.5,.3],'jlo':174.})
    save_model(out/'FSP.npz',TabularPolicy(5),TabularPolicy(9),
               dict(used=100,budget=100,code=digest(train_sources('FSP'))))
    for m in ('Random','Passive','FSP','UniformFull','Tuned_FSP','PriorOnly','UniformCal'):
        assert sf.evaluate('E2',0,m,'test')[0]=='done'
        assert sf.evaluate('E2',0,m,'test')[0]=='resume'
        r=read(sf.path('records','E2',0,m))
        assert r['orlc_used']==150 and r['counts']['events']==9*20 and len(r['candidate_means'])==8
        if m=='Passive':
            assert r['FPR']==r['DR']==0.
