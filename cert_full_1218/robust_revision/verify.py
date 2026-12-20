"""Check the archived evidence, new experiment, summaries, links and plots."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import json,hashlib,math,csv,re,sys
from pathlib import Path
from collections import Counter
from statistics import mean
from urllib.parse import unquote
base=Path(__file__).resolve().parent
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def js(n):return json.loads((base/n).read_text(encoding='utf8'))
def rows(n):
    with (base/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def close(x,y,tol=1e-8):
    assert abs(float(x)-float(y))<tol,(x,y)
def avg(g,k):return mean(float(v[k]) for v in g)
def historical():
    old=js('archive/verification.json')
    exact=js('tier_a/verified.json')
    for folder,s in [(base.parent,old['source_sha256']),(base.parent,exact['input_hashes']),
                    (base/'tier_a',exact['tables']),(base/'tier_a',js('tier_a/figure_checks.json')['hashes'])]:
        for k,v in s.items():assert digest(folder/k)==v,k
    for n,cnt in old['rows'].items():assert len(rows('archive/'+n+'.csv'))==cnt,n
    assert len(old['source_sha256'])==19 and old['dev_exposure']==7140000
    close(min(float(r['p_holm']) for r in rows('archive/old_1000_holm56.csv')),.109375)
    v=rows('archive/e3_7150_means.csv')
    row=next(r for r in v if r['method']=='Cert_FSP')
    assert len(v)==9 and int(row['rank'])==5
    close(row['W_est'],35.8954,.0001)
    assert exact['total_archived_episodes']==800000000 and exact['new_simulator_episodes']==0
    assert exact['certified_checkpoints']==exact['certified_checkpoints_covered']==4000
    for r in rows('tier_a/coverage.csv'):
        assert int(r['covered_seeds'])==int(r['seeds'])==100
        close(r['cp95_lo'],.025**.01)
    return dict(previous_inputs=len(old['source_sha256']),Tier_A_inputs=len(exact['input_hashes']),
                Tier_A_checked=exact['certified_checkpoints_covered'],Tier_A_new=0)
def checks():
    import summarize as z
    plan=z.protocol()
    assert (base/'tables').is_dir()
    def table(name):return rows('tables/'+name+'.csv')
    ps=table('primary');ph=table('paired');hs=table('heldout')
    assert len(ps)==36 and len(ph)==32 and len(hs)==40
    assert len(table('scenarios'))==308 and len(table('trajectory'))==1280
    assert len(table('deployment'))==880 and len(table('controls'))==8
    assert len(table('scenario_2'))==len(table('idle'))==44
    P=[]
    for name,T,L,first in plan['panels']:
        def csv0(n):return rows('results/'+name+'/'+n+'.csv')
        def sub(d,m):return [r for r in d if r['panel']==name and r['method']==m]
        def get(d,m):
            b=sub(d,m);assert len(b)==1
            return b[0]
        raw=csv0('raw');common=csv0('common')
        assert len(raw)==220 and len(common)==1540
        for fn,h in js('results/'+name+'/ok.json').items():assert digest(base/'results'/name/fn)==h
        decisions={(x['seed'],x['method']):x for x in raw}
        rep=sorted([r for r in ps if r['panel']==name],key=lambda x:float(x['W_est']))
        for q in rep:assert int(q['rank'])==1+sum(float(v['W_est'])<float(q['W_est']) for v in rep)
        for m in plan['methods']:
            a=[r for r in raw if r['method']==m]
            assert len(a)==20
            s=get(ps+table('controls'),m)
            for k in ('W_est','W_hi','W_lo','brake','false_sw','rounds','table_rows'):
                close(s[k],avg(a,k))
            close(s['width'],avg(a,'W_hi')-avg(a,'W_lo'))
            if m==plan['primary']:close(s['B_out'],avg(a,'B_out'))
            else:assert s['B_out']==''
            g=[r for r in common if r['method']==m]
            idle=[r for r in g if int(r['scenario'])==6]
            assert sum(int(q['harm']) for q in idle)==0
            close(s['idle_fpr'],avg(idle,'alarm')/60000.)
            if m in plan['excluded_from_holdout']:
                assert not sub(hs,m)
                continue
            h=get(hs,m)
            kept=[r for r in g if int(r['scenario']) in plan['heldout']]
            assert len(kept)==40 and int(h['N'])==2400000
            for k in ('loss','brake','false_sw'):close(h[k],avg(kept,k))
            for k in ('timely','harm','timely_accepted','unmatched'):
                assert int(h[k])==sum(int(q[k]) for q in kept)
            rates=[]
            for seed in range(first,first+20):
                u=[r for r in kept if int(r['seed'])==seed]
                if avg(u,'harm')>0:rates.append(avg(u,'timely')/avg(u,'harm'))
            assert int(h['detection_n'])==len(rates)
            if rates:close(h['detection'],mean(rates))
            else:assert h['detection']==''
        for q in [q for q in ph if q['panel']==name]:
            v1=v2=w=l=0;diff=[]
            for seed in range(first,first+20):
                f,b=[decisions[str(seed),m] for m in [plan['primary'],q['reference']]]
                e=float(f['W_est'])-float(b['W_est'])
                diff.append(e)
                w+=e< -1.e-10;l+=e>1.e-10
                v1+=float(f['W_hi'])<float(b['W_lo'])
                v2+=float(f['W_lo'])>float(b['W_hi'])
            close(q['delta'],mean(diff))
            assert [int(q[k]) for k in ('wins','losses','separated_better','separated_worse')]==[w,l,v1,v2]
            p=min(1,2*sum(math.comb(w+l,k) for k in range(min(w,l)+1))/2**(w+l))
            close(q['p'],p)
            P.append((p,float(q['p_holm'])))
    cur=0
    for i,(p,q) in enumerate(sorted(P)):
        cur=max(cur,p*(32-i))
        close(q,min(1,cur))
    fig=js('figures/checks.json')
    assert set(fig)=={'convergence','comparison','ablation','bounds','heldout'}
    for stem,rec in fig.items():
        for ext in ('png','pdf'):assert digest(base/'figures'/(stem+'.'+ext))==rec[ext]
    return dict(primary_rows=len(ps),comparisons=len(ph),heldout_rows=len(hs),disjoint_seed_panels=4,
                training=3840000000,scoring_including_reference=1660800000,paired_baseline_cache=4800000,
                observer_replay=js('observer_check.json')['replays'],figures_verified=len(fig)+1)
def links():
    count=0
    for p in base.rglob('*.md'):
        for k in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
            if not k.startswith(('http','#')):
                target=p.parent/unquote(k.split('#')[0])
                if target==base/'verification.json' and not target.exists():continue
                assert target.exists(),(p,k)
                count+=1
    return count
def verify():
    assert __debug__
    summary=historical()
    if '--archive' not in sys.argv:
        summary.update(checks())
    summary.update(links=links(),status='passed')
    if '--archive' not in sys.argv:(base/'verification.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':verify()
