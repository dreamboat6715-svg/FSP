"""Compute action costs to go for observable histories, verify the backward pass by an independent LP."""
from fit import *
import json
weights=[1.,10.,-10.]
temp=0.02
smooth=.1
def export(p):
    c=np.array(weights)@p.c
    mass=x.groupby(keys).n.sum()/420000.
    root={}
    for v,ids in p.groups.items():
        if len(v)==3:
            c[p.idx[v[:2]]]+=min(c[ids])
            if v[1]==0:root[v[0]]=root.get(v[0],0.)+mass[p.k[ids[0]]]
    check=sum(min(c[ids]) for v,ids in p.groups.items() if len(v)==1)
    optimum=p.solve(weights)
    assert abs(check-np.array(weights)@p.c@optimum)<1e-8
    rows=[]
    for v,ids in p.groups.items():
        d=root[v[0]] if len(v)==1 else mass[p.k[ids[0]]]
        row=dict(h1=v[0],a=-1 if len(v)==1 else v[1],h2=0 if len(v)==1 else v[2],mass=d)
        row.update({f'gap{i}':-1. for i in range(5)})
        for j in ids:row[f'gap{p.k[j][-1]}']=(c[j]-min(c[ids]))/d
        rows.append(row)
    pd.DataFrame(rows).to_csv('prior.csv',index=False,float_format='%.16g')
    out=dict(objective=weights,tau=temp,uniform_fraction=smooth,dev_seeds=[6370,6371],test_seeds=[7150,7169],
             per_seed_episodes=8000000,methods=19,primary='FSP_One',support=len(rows),optimal_summed_cost=check,
             targets=['mean_loss','idle_episode_fpr','attack_episode_recall'],test='All 18 pairwise primary comparisons x 3 metrics. Holm two-sided sign tests over 54 comparisons.')
    Path('spec.json').write_text(json.dumps(out,indent=2))
    print(out)
if __name__=='__main__':export(Problem())
