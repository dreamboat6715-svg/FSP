"""Final validation of history-only deferral, link prioritization, and time-sensitive windows."""
import sys,time,itertools
from pathlib import Path
from challenger20 import (ROOT,read,put,NAMES,cost,load_model,model_path,canonical_config,OPP_TRIE,regularize,
    evaluate_fixed,np,TabularPolicy,hashfile,transform,dominates)
def deploy(pol,opt):
    if len(opt)==7:
        return transform(pol,read(ROOT/'dev/chosen.json')['settings'],opt)
    mid,final,late,first,second,threshold=opt
    base=read(ROOT/'dev/chosen.json')['settings']
    # During the first opportunity, defer or allow a limited response if a second link is anomalous.
    # During later opportunities preserve learned mass, respecting the resource mask.
    p=transform(pol,base,[.95,mid,final,1.,late,second,0])
    for h in p.table:
        if len(h)==3:
            q=np.zeros(5)
            if h[-1]//192 & 1:
                q[3]=first
            q[0]=1.-q[3]
            p.table[h]=q
        elif len(h)==7 and threshold:
            # Use a precision-oriented window for a new signal on link 2.
            flags=h[-1]//192
            prev=h[-3]//192
            if flags & 1 and not prev & 1:
                q=p.table[h].copy()
                q[4]+=q[3]*threshold
                q[3]*=(1-threshold)
                p.table[h]=q
    return p
def stage(idx,options,models,n):
    out=[]
    for opt in options:
        samples=[]
        for j,pol in enumerate(models):
            start=120000000+idx*1000000+j*100000
            x=evaluate_fixed(canonical_config(),OPP_TRIE,deploy(pol,opt),np.zeros((2,2)),np.zeros(5),np.arange(start,start+n))
            samples.append({k:x[k] for k in NAMES})
        mean={k:float(np.mean([x[k] for x in samples])) for k in NAMES}
        out.append(dict(settings=opt,scores=samples,mean=mean,cost=cost(mean)))
        print(idx,opt,round(cost(mean),5),[round(v,6) for v in mean.values()],flush=True)
    put(ROOT/'dev'/f'gate_{idx}.json',out)
    return out
def main():
    models=[load_model(model_path('dev',s,'Certified_FSP')) for s in range(3)]
    old=read(ROOT/'dev/challenge_choice.json')
    assert old['accepted']
    ref=old['settings']
    candidates=[ref]+[(mid,final,late,first,bias,mask)
       for mid,bias in ((.90,250.),(.97,500.)) for final in (.55,.90)
       for late,mask in ((0.,0.),(.45,0.),(.45,1.),(1.,1.)) for first in (0.,.04,.1)]
    stage1=stage(1,candidates,models[:1],2048)
    def order(x,base):
        gap=sum(max(0,x['mean'][k]-base['mean'][k])*weight for k,weight in
                [('L_max',1.),('FPR',50.),('false_switches',10.),('braking_prob',40.)])
        return gap+max(0,base['mean']['DR']-x['mean']['DR'])*25+x['cost']
    best=sorted(stage1[1:],key=lambda x:order(x,stage1[0]))[:6]
    second=stage(2,[ref]+[x['settings'] for x in best],models,6000)
    candidates=[x for x in second[1:] if dominates(x,second[0])]
    top=min(candidates or second[1:],key=lambda x:order(x,second[0]))
    final=stage(3,[ref,top['settings']],models,20000)
    use=bool(candidates) and dominates(final[1],final[0])
    winner=final[int(use)]['settings']
    put(ROOT/'dev'/'locked.json',dict(settings=winner,gate_accepted=use,check=final,
        base=hashfile(ROOT/'dev/chosen.json'),challenge=hashfile(ROOT/'dev/challenge_choice.json'),
        source=hashfile(Path(__file__)),transform=hashfile(Path(__file__).with_name('challenger20.py'))))
    print('LOCKED',winner,flush=True)
if __name__=='__main__':
    main()
