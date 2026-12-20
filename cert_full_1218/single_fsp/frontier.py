"""Upper/lower envelopes based on defender sequence form. No confirmation data."""
from fit import *
import json
def envelopes():
    comparisons=[]; bounds=[];details=[]
    for s in [6370,6371,0]:
        p=Problem(s)
        alt=6370+6371-s if s else 0
        other=p.make(aggregate(alt))
        lo=p.solve([1,0,0]);top=p.solve([0,0,-1])
        l0=(p.c@lo)[0];h0=(p.c@top)[2]
        floor0=(p.c@p.solve([1,0,0],cap=0))[0]
        ceil0=(p.c@p.solve([0,0,-1],cap=0))[2]
        assert p.solve([1,0,0],cap=0,maxloss=l0+1.e-6,minhit=h0-1.e-6) is None
        assert p.solve([1,0,0],maxloss=l0+1.e-6,minhit=h0-1.e-6) is None
        req_for_loss=p.c@p.solve([0,1,0],maxloss=l0+.00001)
        need_for_recall=p.c@p.solve([0,1,0],minhit=h0-.00001)
        details.append(dict(development=s,min_loss=l0,max_recall=h0,zero_fp_min_loss=floor0,zero_fp_max_recall=ceil0,
                     min_fp_if_near_min_loss=req_for_loss[1],min_fp_if_near_top_recall=need_for_recall[1],
                     simultaneous_maxima=False,independent_of_false_alarm_cap=True))
        for goal,w in [('loss',[1,0,0]),('recall',[0,0,-1]),('weighted',[1,10,-10])]:
            for lim in [0,.0005,.001,.002,.003,.004,.005,.006,.007,.008,.009,.01,.011,.012,.013,.014,.015,.0175,.02,.0225,.025,.0275,.03,.0325,.035,.0375,.04,.05,1.]:
                y=p.solve(w,lim)
                L,F,H=p.c@y
                assert F<lim+1e-7
                bounds.append(dict(development=s,goal=goal,fpr_limit=lim,loss=L,fpr=F,recall=H))
                if s!=0:
                    l,f,h=other@y
                    comparisons.append(dict(fit=s,check=alt,goal=goal,fpr_limit=lim,loss=l,fpr=f,recall=h))
    tab=pd.DataFrame(bounds)
    for k,b in tab.groupby(['development','goal']):
        if k[1]=='loss':assert (np.diff(b.loss)<=1e-7).all()
        if k[1]=='recall':assert (np.diff(b.recall)>=-1e-7).all()
    for w,n in [(tab,'frontier'),(pd.DataFrame(comparisons),'cross_dev'),(pd.DataFrame(details),'limits')]:
        w.to_csv(n+'.csv',index=False,float_format='%.14g')
    print(pd.DataFrame(details).to_string(index=False))
    print(pd.DataFrame(comparisons).query("goal=='weighted' and fpr_limit==1").to_string(index=False))
if __name__=='__main__':envelopes()
