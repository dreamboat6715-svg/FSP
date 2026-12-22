"""Extra out-of-sample calibration challenge. Only access development data.
A challenger must improve all five criteria twice or the original choice is retained.
"""
import os,sys,time,itertools
from pathlib import Path
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[v]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tune20 import ROOT,read,put,NAMES,cost,load_model,model_path,canonical_config,OPP_TRIE,regularize,evaluate_fixed,np
from cbtc_fsp.observations import TabularPolicy
from cbtc_fsp.storage20 import hashfile

def transform(raw,base,option):
    if option is None:
        return regularize(raw,base)
    start,middle,end,wait,late,link_bias,when_dual=option
    policy=TabularPolicy(5,dict(raw.table))
    for n,strength in enumerate((start,middle,end),1):
        subset={h:w for h,w in raw.table.items() if len(h)==2*n+1}
        config=dict(base,strength=strength,first_idle=wait,final_short=late,primary_bias=link_bias)
        vals=regularize(TabularPolicy(5,subset),config).table
        if n==1 and when_dual:
            # Give the second link priority only if it also shows evidence.
            # This also retains an idle option and the learned FSP component.
            extra=regularize(TabularPolicy(5,subset),dict(config,first_idle=.15,primary_bias=.08)).table
            for h in subset:
                if h[-1]//192 & 1:
                    vals[h]=extra[h]
        policy.table.update(vals)
    return policy

def stage(idx,options,models,n):
    base=read(ROOT/'dev/chosen.json')['settings']
    out=[]
    for option in options:
        samples=[]
        for j,model in enumerate(models):
            start=110000000+idx*1000000+j*100000
            policy=transform(model,base,option)
            d=evaluate_fixed(canonical_config(),OPP_TRIE,policy,np.zeros((2,2)),np.zeros(5),np.arange(start,start+n))
            samples.append({k:d[k] for k in NAMES})
        mean={k:float(np.mean([x[k] for x in samples])) for k in NAMES}
        out.append(dict(settings=option,scores=samples,mean=mean,cost=cost(mean)))
        print(idx,option,round(cost(mean),5),[round(v,5) for v in mean.values()],flush=True)
    put(ROOT/'dev'/f'challenge_{idx}.json',out)
    return out
def dominates(item,ref):
    return all(item['mean'][k]<ref['mean'][k] for k in ('L_max','FPR','braking_prob','false_switches')) and item['mean']['DR']>ref['mean']['DR']
def main():
    models=[load_model(model_path('dev',s,'Certified_FSP')) for s in range(3)]
    options=[None]+[(start,mid,.80,wait,late,bias,duo)
        for start,wait in ((.95,1.),(.8,.85),(.72,.65)) for mid,bias in ((.96,48.),(.90,120.))
        for late in (.0,.5,1.) for duo in (0,1)]
    stage1=stage(1,options,models[:1],1536)
    sel=sorted(stage1[1:],key=lambda x:(not dominates(x,stage1[0]),x['cost']))[:5]
    second=stage(2,[None]+[x['settings'] for x in sel],models,5000)
    eligible=[x for x in second[1:] if dominates(x,second[0])]
    finalist=sorted(eligible or second[1:],key=lambda x:x['cost'])[0]
    full=stage(3,[None,finalist['settings']],models,15000)
    accepted=bool(eligible) and dominates(full[1],full[0])
    put(ROOT/'dev'/'challenge_choice.json',dict(accepted=accepted,settings=full[1]['settings'] if accepted else None,
        code=hashfile(Path(__file__)),base=hashfile(ROOT/'dev/chosen.json'),validation=full))
    print('ACCEPTED',accepted,flush=True)
if __name__=='__main__':
    main()
