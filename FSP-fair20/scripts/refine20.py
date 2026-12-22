"""Validation-only refinement. No E2 or E4 outcomes enter model selection."""
from tune20 import *
if __name__=='__main__':
    models=[load_model(model_path('dev',s,'Certified_FSP')) for s in range(3)]
    champion=read(ROOT/'dev'/'shortlist.json')[0]['settings']
    params=[None,champion]
    # Distinguish a late, low-latency decision from a high-precision check.
    for strength,wait,last in itertools.product([.55,.8],[.42,.6,.74,.85],[0.,.45,1.]):
        params.append(asdict(Settings(strength,1.,1.,wait,12.,0.,0.,.05,1.,last,1.)))
    trial=write_trial(4,models[:2],params,1024,104000000)
    next_trial=[None,champion]
    for t in trial[:3]:
        if t['settings'] is None:
            continue
        for bias,persist,cool,expo in [(12,1,.05,1),(40,1,.02,1),(6,2,.25,1),
                                         (20,3,.5,1.6),(8,1.,.05,.6),(8,1.,.0,1.6)]:
            next_trial.append(dict(t['settings'],primary_bias=bias,persistence=persist,cooldown=cool,exponent=expo))
    stage5=write_trial(5,models,next_trial,1536,105000000)
    all_final=[None,champion]
    for t in stage5:
        if t['settings'] not in all_final:
            all_final.append(t['settings'])
        if len(all_final)==6:
            break
    stage6=write_trial(6,models,all_final,10000,106000000)
    raw=next(r for r in stage6 if r['settings'] is None)
    eligible=[r for r in stage6 if all(r['mean'][k]<=raw['mean'][k] for k in
              ('L_max','false_switches','braking_prob','FPR')) and r['mean']['DR']>=raw['mean']['DR']]
    best=eligible[0]
    put(ROOT/'dev'/'chosen.json',dict(**best,validation_reference=raw,
        rule='lowest validation cost subject to no regression in max loss, FPR, DR, false switches and braking vs raw FSP',
        calibration_source=hashfile(Path(__file__)),defense_source=hashfile(ROOT.parents[1]/'cbtc_fsp/defense20.py')))
    print('Frozen',best['settings'],best['mean'],flush=True)
