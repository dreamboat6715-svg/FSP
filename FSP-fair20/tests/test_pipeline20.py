"""Regression tests for paired scoring, storage and the frozen deployment."""
from pathlib import Path
import json,math,sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cbtc_fsp.storage20 import TabularPolicy,save_model,load_model,put,read,hashfile
from cbtc_fsp.evaluation20 import lower_bound,UPPER_ALPHA,LOWER_ALPHA,test_seeds as make_seeds
from cbtc_fsp.defense20 import regularize,Settings
from dataclasses import asdict
from summarize20 import sign_test

def test_zero_table_storage(tmp_path):
    path=tmp_path/'empty.npz'
    save_model(path,TabularPolicy(5),TabularPolicy(9),{})
    for role,n in [('D',5),('A',9)]:
        loaded=load_model(path,role)
        assert loaded.n_actions==n and not loaded.table
        with np.load(path,allow_pickle=False) as data:
            assert data['p'+role].shape==(0,n)
    np.savez(path,hD=np.zeros((0,9),np.int32),hA=np.zeros((0,9),np.int32),pA=np.array([]),pD=np.array([]))
    put(path.with_suffix('.json'),dict(sha256=hashfile(path)))
    assert load_model(path).n_actions==5 and load_model(path,'A').n_actions==9
    path.write_bytes(b'bad')
    with pytest.raises(RuntimeError):
        load_model(path)

def test_no_overlap_and_exact_tail():
    keys=np.concatenate([make_seeds(g,s,n) for g,n in (('E2',10000),('E4',8000)) for s in range(20)])
    assert len(keys)==len(set(keys))==360000
    assert math.isclose(.01+340*UPPER_ALPHA+3120*LOWER_ALPHA,.05)
    assert lower_bound(10.,10000)==pytest.approx(10.-112.5*math.sqrt(math.log(3120/.02)/20000))
    assert sign_test(6,0)==.03125 and sign_test(20,0)==2**-19

def test_policy_mixture_preserves_raw_table():
    a=(0,0,384)
    b=(0,0,384,2,392)
    raw=TabularPolicy(5,{a:np.full(5,.2),b:np.full(5,.2)})
    opt=asdict(Settings(.80,1.,1.,.85,20.,0.,0.,.5,1.6,.45,3.))
    result=regularize(raw,opt)
    np.testing.assert_allclose(result.table[b],[1.,0.,0.,0.,0.])
    assert np.all(result.table[a][3:]==0.)
    for h in (a,b):
        assert math.isclose(result.table[h].sum(),1.)
        np.testing.assert_array_equal(raw.table[h],np.full(5,.2))
    assert not regularize(TabularPolicy(5),opt).table

def test_diagnostic_alert_matches_forward_simulator():
    from zero_fpr20 import (canonical_config,pack_params,nb_init_state,nb_step_one_slot,
                            alert,label,nb_encode_obs_and_masks,_FIXED,_nb_scripted_attacker)
    cfg=canonical_config()
    ip,fp,meta,probs=pack_params(cfg)
    for seed in [117,991,3456]:
        for script in _FIXED[:6]:
            for job in range(1,5):
                for launch in (1,2,3):
                    st=nb_init_state(seed,ip,fp)
                    _,oa,_,ma=nb_encode_obs_and_masks(ip,fp,meta,st[7],st[13],st[14],st[15],st[18],st[23],st[24])
                    for t in range(5):
                        other=_nb_scripted_attacker(script,t,oa,ma,ip[0],ip[13])
                        if t==launch:
                            y=label((job-1)//2,st[16],st[17])
                            expected=alert(seed,launch,job,y,probs,cfg.p_fail)
                        _,oa,_,ma,_,_=nb_step_one_slot(seed,job if t==launch else 0,other,ip,fp,meta,probs,*st)
                        if t==launch+(job-1)%2:
                            assert st[23][12]!=0
                            assert (st[23][12]==2)==expected

def test_deployment_no_scenario_input(monkeypatch):
    import gates20
    from challenger20 import transform
    cfg=asdict(Settings(.80,1.,1.,.85,20.,0.,0.,.5,1.6,.45,3.))
    monkeypatch.setattr(gates20,'read',lambda _:{'settings':cfg})
    opt=[.97,.90,1.,.1,500.,1.]
    a=(0,0,192)
    b=a+(0,384)
    c=b+(0,192)
    raw=TabularPolicy(5,{h:np.full(5,.2) for h in (a,b,c)})
    result=gates20.deploy(raw,opt)
    np.testing.assert_allclose(result.table[a],[.9,0.,0.,.1,0.])
    assert result.table[b][1]>.95 and result.table[c][3]==0.
    for h,p in result.table.items():
        assert np.all(p>=0.) and np.isclose(p.sum(),1.)
        np.testing.assert_array_equal(raw.table[h],np.full(5,.2))
