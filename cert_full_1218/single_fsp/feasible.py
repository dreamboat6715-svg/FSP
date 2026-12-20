"""After confirmation, check the feasibility of jointly matching the leading observations.
For each seed allow a separate realization plan but one nonanticipative policy across all scenarios.
All unobserved-action diagnostics remain in memory. The test solver is not a training step.
"""
import fit, json
from fit import *
from fixture import sha
from scipy.sparse import block_diag, csr_matrix
from analysis import seeds
def get_data():
    f=Path('audit_totals.csv')
    assert sha(f)==Path('audit_totals.sha256').read_text().split()[0]
    d=pd.read_csv(f)
    assert set(d['sample'])==set(seeds)
    assert not d.duplicated(['sample','scenario']+keys).any()
    assert d.groupby(['sample','scenario']).n.sum().eq(30000*17).all()
    assert d.groupby(['sample','scenario']).ngroups==140
    assert d[d.scenario<6].attacked.eq(d[d.scenario<6].n).all()
    assert d[d.scenario==6].attacked.eq(0).all()
    assert d[d.scenario==6].hit.eq(0).all()
    assert d.groupby(['sample','scenario','h1','a','h2']).n.nunique().eq(1).all()
    h=d.groupby(['sample','scenario','h1','a','h2']).n.first().groupby(level=[0,1,2,3]).sum()
    assert h.groupby(level=[0,1,2]).nunique().eq(1).all() and h.groupby(level=[0,1,2]).size().eq(5).all()
    assert h.groupby(level=[0,1,3]).sum().eq(30000).all()
    return d
def integrate(p,s,m):
    # Exact expectation over all policy draws on recorded physical keys.
    # At missing final histories, idle gives a reference, with a conservative error bound.
    q=pd.read_csv(f'data/{m}_{s}.csv').set_index(['h1','h2']).to_dict('index')
    y=np.zeros(len(p.k));unseen=np.zeros(2)
    r=fit.x[fit.x['sample']==s]
    dims=['h1','a','h2','b']
    st=r[r.scenario<6].groupby(dims).n.sum()/(30000*6)
    sf=r[r.scenario==6].groupby(dims).n.sum()/30000
    for i,k in enumerate(p.k):
        if len(k)==2:y[i]=q[(k[0],0)]['p'+str(k[1])]
        else:
            h,a,z,b=k;reach=y[p.idx[(h,a)]]
            if (h,z) in q:y[i]=reach*q[(h,z)]['p'+str(b)]
            elif b==0:
                y[i]=reach
                unseen+=reach*np.array([st.get(k,0.),sf.get(k,0.)])
    assert max(abs(csr_matrix(p.A)@y-p.y))<1e-9
    l,f,h=p.c@y
    return dict(seed=s,method=m,mean_loss=l,fpr=f,recall=h,missing_active=unseen[0],missing_normal=unseen[1],
        loss_error_bound=42*unseen[0],fpr_error_bound=unseen[1],recall_error_bound=unseen[0])
def run():
    from analysis import load,same
    out=Path('evidence')
    out.mkdir(exist_ok=True)
    tests=get_data()
    archive=pd.read_csv('summary/overview.csv').set_index('method')
    stats=pd.read_csv('summary/per_seed.csv').set_index(['seed','method'])
    main=load('common')
    b0=main[main.method=='B0_NoInspect'].set_index(['seed','scenario']).sort_index()
    zero=tests[(tests.a==0)&(tests.b==0)].groupby(['sample','scenario']).sum()
    same((zero.loss/zero.n).values,b0.loss.values)
    # Only this isolated process uses the diagnostic sample.
    fit.x=tests
    A=[];b=[];c=[];int_rows=[];topologies=[];dual=[]
    for s in seeds:
        p=Problem(s)
        assert all(len(k)==2 or ((k[2]-1)//20736)%8==k[1] for k in p.k)
        A.append(csr_matrix(p.A));b.append(p.y);c.append(p.c)
        topologies.append([(None if len(k)==1 else p.idx[k[:2]],v) for k,v in p.groups.items()])
        for m in ('FSP_One','Abl_NoFSP'):
            v=integrate(p,s,m)
            for j,name in [('mean_loss','loss'),('fpr','fpr'),('recall','recall')]:
                v[name+'_vs_draw']=v[j]-stats.loc[(s,m),name]
            int_rows.append(v)
    pd.DataFrame(int_rows).to_csv(out/'conditional.csv',index=False,float_format='%.15g')
    A=block_diag(A,format='csr');B=np.concatenate(b);C=np.hstack(c)/len(seeds)
    def solve(w,loss=None,fpr=None,rec=None,certificate=None):
        U=[];u=[]
        for vec,cap in [(C[0],loss),(C[1],fpr),(-C[2],None if rec is None else -rec)]:
            if cap is not None:U.append(vec);u.append(cap)
        # Row and objective scaling prevents low-frequency histories being rounded out.
        for method,scale in [('highs-ds',100000.),('highs-ipm',10000.),('highs-ds',1000.)]:
            r=linprog((np.array(w)@C)*scale,A_ub=np.array(U)*scale if U else None,
                      b_ub=np.array(u)*scale if u else None,A_eq=A,b_eq=B,bounds=(0,1),method=method,
                      options={'primal_feasibility_tolerance':1.e-8,'dual_feasibility_tolerance':1.e-8})
            if r.success or r.status==2:break
        if r.status==2:return None
        assert r.success,r.message
        assert max(abs(A@r.x-B))<1.e-7
        v=C@r.x
        if U:assert max(np.array(U)@r.x-u)<=1e-7
        if certificate:
            # A feasible penalty vector and a separate backwards pass give a lower bound.
            assert loss is not None and rec is not None and fpr is None and w==[0,1,0]
            mu,nu=np.maximum(0.,-r.ineqlin.marginals)
            lb=-mu*loss+nu*rec
            for m,groups in zip(c,topologies):
                cost=(m[1]+mu*m[0]-nu*m[2]).copy()
                for pid,ids in groups:
                    if pid is not None:cost[pid]+=min(cost[ids])
                lb+=sum(min(cost[ids]) for pid,ids in groups if pid is None)/len(topologies)
            assert abs(v[1]-lb)<1.e-7,(certificate,lb,v)
            dual.append(dict(target=certificate,loss_price=mu,recall_price=nu,primal=v[1],backward_lower=lb,gap=abs(v[1]-lb)))
        return v
    one=archive.loc['FSP_One']
    base=archive.drop(index='FSP_One')
    rows=[]
    for method,d in [('all',archive),('others',base),('original_nine',archive.iloc[:9]),('without_B0',archive.drop(index='B0_NoInspect')),('FSP_One',archive.loc[['FSP_One']])]:
        L=d.loss.min();F=d.fpr.min();R=d.recall.max()
        best=solve([0,1,0],loss=L,rec=R,certificate=method)
        best_f=solve([1,0,0],fpr=F,rec=R)
        best_r=solve([0,0,-1],loss=L,fpr=F)
        rows.append(dict(target=method,loss=L,fpr=F,recall=R,feasible=best is not None and best[1]<=F+1e-8,
                        min_fpr_matching_loss_recall=best[1] if best is not None else None,
                        min_loss_matching_fpr_recall=best_f[0] if best_f is not None else None,
                        max_recall_matching_loss_fpr=best_r[2] if best_r is not None else None))
    pd.DataFrame(rows).to_csv(out/'joint.csv',index=False,float_format='%.14g')
    assert any(e['target']=='all' for e in dual)
    pd.DataFrame(dual).to_csv(out/'dual.csv',index=False,float_format='%.16g')
    diag=[]
    for f in sorted(set([0,.001,.002,.003,.004,.005,.006,.007,.008,.009,.01,.011,.012,.013,.014,.015,.0175,.02,.025,.03,.035,.04,1.,float(one.fpr)])):
        l=solve([1,0,0],fpr=f)
        r=solve([0,0,-1],fpr=f)
        diag.append(dict(fpr_bound=f,lowest_loss=l[0],highest_recall=r[2]))
    pd.DataFrame(diag).to_csv(out/'envelope.csv',index=False,float_format='%.15g')
    audit=dict(joint_attainment=bool(rows[0]['feasible']),constraints=A.shape[0],variables=A.shape[1],
            exact_zero_min_loss=diag[0]['lowest_loss'],exact_zero_max_recall=diag[0]['highest_recall'],
            inspected_paths=20*7*30000*17,baseline_paths=4200000,B0_match_verified=True,fit_used_for_inference=False)
    (out/'verified.json').write_text(json.dumps(audit,indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    print(audit)
if __name__=='__main__':run()
