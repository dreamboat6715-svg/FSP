"""Independent full-budget confirmation. Originals are read-only. Run from single_fsp."""
from fixture import *
import csv
sys.path.insert(0,str(old))
import final_run
os.chdir(here)
def generate():
    driver,ev=final_run.build_variant()
    ev=once(ev,'struct AttackerEvalStats {','struct AttackerEvalStats {\n    score::Counts audit;')
    ev=once(ev,'        const double dJ = r.J - base.J;', '        st.audit.add(r.audit);\n        const double dJ = r.J - base.J;')
    ev=once(ev,'struct PolicyEvalSummary {','struct PolicyEvalSummary {\n    score::Counts worst_audit;')
    ev=once(ev,'    out.W_est = best_it->loss_mean;','    out.worst_audit=best_it->audit;\n    out.W_est = best_it->loss_mean;')
    driver=once(driver,'#include "balance.hpp"','#include "balance.hpp"\n#include "one.hpp"')
    for op in ['*','%','/']:
        driver=once(driver,('n_seeds' if op=='*' else 'job')+' '+op+' 17',('n_seeds' if op=='*' else 'job')+' '+op+' 19')
    driver=once(driver,'        } else {\n            int variant=mi-9;',r'''        } else if(mi>=17) {
            const auto& f=fsp_main[si];
            r.exp="E3";r.scenario="main";r.method=(mi==17?"FSP_One":"Abl_NoFSP");
            if(mi==17){
                r.train_episodes=f.used_episodes;r.rounds=f.rounds;r.selected_round=f.selected_round_D;
                r.table_rows=f.deployed_def.size();
            }
            single::Policy fixed(main_cfg,f.deployed_def,mi==17);
            fixed.save(out_dir+"/"+r.method+"_"+std::to_string(seed)+".csv");
            r.ev=evaluate_defender(main_cfg, seed, ec, ref,fixed,att_pool);
        } else {
            int variant=mi-9;''')
    driver=once(driver,'p95_2,p95_3\\n"<<std::setprecision(16);','p95_2,p95_3,"<<score::Counts::names()<<"\\n"<<std::setprecision(16);')
    driver=once(driver,'<<v.p95_3<<"\\n";','<<v.p95_3<<","<<v.audit<<"\\n";')
    driver=once(driver,'    return (pf&&rf)?0:1;',r'''    std::ofstream af(out_dir+"/worst.csv");
    af<<"seed,method,N,"<<score::Counts::names()<<"\n";
    for(const auto& row:eval_out)af<<row.seed<<","<<row.method<<","<<ec.N_eval_lo<<","<<row.ev.worst_audit<<"\n";
    return (af&&pf&&rf)?0:1;''')
    return driver,ev
def files():
    return [*source.glob('*.hpp'),source/'run_tierB.cpp',*[old/w for w in ('final_run.py','run.py','project.hpp','balance.hpp','frontier.cpp')],
            *[here/w for w in ('fixture.py','confirm.py','one.hpp','audit.hpp','fit.py','freeze.py','prior.csv','spec.json','development.csv')]]
def run():
    out=here/'data'
    out.mkdir(exist_ok=False)
    spec=json.loads(Path("spec.json").read_text())
    first,last=spec['test_seeds']
    assert (first,last)==(7150,7169)
    driver,ev=generate()
    spec.update(upper=600000,lower=30000,candidates=10,reference=150000,family=800,hashes={p.relative_to(here.parent).as_posix():sha(p) for p in files()})
    with tempfile.TemporaryDirectory(dir=here,prefix='build_') as tmp:
        d=Path(tmp)
        prepare(d)
        shutil.copyfile('one.hpp',d/'one.hpp')
        (d/'driver.cpp').write_text(driver,encoding='utf8')
        (d/'measure.hpp').write_text(ev,encoding='utf8')
        spec.update(compiled={n:sha(d/n) for n in ('measure.hpp','driver.cpp','sim.hpp')})
        (out/'protocol.json').write_text(json.dumps(spec,indent=2),encoding='utf8')
        exe=build(d,driver,'driver')
        with (out/'progress.log').open('w') as f:
            sp.run([str(exe),str(first),'800','--seeds','20','--threads','14','--out','data'],stdout=f,check=True)
    for n,N in [('raw',380),('common',2660),('worst',380),('reference',20)]:
        assert len((out/(n+'.csv')).read_text().splitlines())==N+1,n
    (out/'ok.json').write_text(json.dumps({p.name:sha(p) for p in sorted(out.glob('*.csv'))},indent=2))
    print('full run complete')
if __name__=='__main__':run()
