"""Independent validation of a single, common FSP output rule. Never reads formal test data."""
import sys,os,time,itertools
from dataclasses import asdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cbtc_fsp.storage20 import *
from cbtc_fsp.fast_orlc import OPP_TRIE
from cbtc_fsp.metrics20 import evaluate_fixed
from cbtc_fsp.defense20 import Settings,regularize
from cbtc_fsp.config import canonical_config

NAMES=['L_max','L_mean','FPR','DR','false_switches','braking_prob','idle_false_switches','idle_loss']
def cost(x):
    # Development loss only, never a reported metric. Penalties in task-seconds.
    return (x['L_max']+.25*x['L_mean']+30*x['FPR']+9*(1-x['DR'])+
            6*x['false_switches']+12*x['braking_prob']+4*x['idle_false_switches'])

def test(pol,par,seed0,n):
    r=evaluate_fixed(canonical_config(),OPP_TRIE,regularize(pol,par),np.zeros((2,2)),
                     np.zeros(5),np.arange(seed0,seed0+n))
    return {k:r[k] for k in NAMES}

def write_trial(idx,policies,params,n,offset):
    trials=[]
    for i,par in enumerate(params):
        scores=[test(p,par,offset+j*10000,n) for j,p in enumerate(policies)]
        avg={k:float(np.mean([s[k] for s in scores])) for k in NAMES}
        entry=dict(settings=par,scores=scores,mean=avg,cost=cost(avg))
        trials.append(entry)
        print(idx,i,round(entry['cost'],5),[round(v,5) for v in avg.values()],flush=True)
    trials.sort(key=lambda a:a['cost'])
    put(ROOT/'dev'/f'stage_{idx}.json',trials)
    return trials

def main():
    models=[load_model(model_path('dev',s,'Certified_FSP')) for s in range(3)]
    init=[None]
    for early,late,wait in itertools.product([.05,.5,.95],[.15,.92],[0,.55]):
        init.append(asdict(Settings(.65,early,late,wait,2.0,.025)))
    init += [asdict(Settings(.0,.5,.5,0,2.,q)) for q in (0.,.1)]
    a=write_trial(1,models[:1],init,1024,101000000)
    tweaks=[None]
    for row in a[:3]:
        if row['settings'] is None: continue
        for strength,bias,repeat,q in [(.35,2.,0.,0.),(.7,1.,.25,.01),(.85,4.,.25,0.),
                                        (.75,8.,0.,.01),(.75,2.,-.25,.01),(.85,2.,0.,0.)]:
            tweaks.append(dict(row['settings'],strength=strength,primary_bias=bias,repeat=repeat,quiet_scale=q))
        tweaks.append(row['settings'])
    b=write_trial(2,models[:2],tweaks,1536,102000000)
    final=[None]+[x['settings'] for x in b if x['settings'] is not None][:4]
    c=write_trial(3,models,final,4096,103000000)
    put(ROOT/'dev'/'shortlist.json',c)
    print('SHORTLIST',c[0],flush=True)
if __name__=='__main__':
    main()
