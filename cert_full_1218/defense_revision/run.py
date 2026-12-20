"""Run only the revised E3, with the local, unchanged synthetic game as a fixture.
The generator reuses the original runner's five jobs and common evaluation panel.
No opponent model, executable or simulation source is exported.
"""
from pathlib import Path
import subprocess as sp, os, argparse, json, hashlib, tempfile, csv
here=Path(__file__).resolve().parent
os.chdir(here)
source=here.parent/'src'
def read(name):return (source/name).read_text(encoding='utf-8-sig')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def replace(s,a,b):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,b)
def generate():
    ev=read("evaluator.hpp")
    # Passive copies of summary statistics that the original evaluation already computes.
    ev=replace(ev,"struct PolicyEvalSummary {","struct PolicyEvalSummary {\n    std::array<AttackerEvalStats,7> panel{};")
    ev=replace(ev,"script_sum += st.loss_mean;","out.panel[s]=st;\n        script_sum += st.loss_mean;")
    ev=replace(ev,"out.idle_loss = idle_st.loss_mean;","out.panel[6]=idle_st;\n    out.idle_loss = idle_st.loss_mean;")
    s=read('run_tierB.cpp')
    s=s[:s.index("        } else if (mi == 15)")]
    s=s[:s.index("    const std::vector<std::string> abl_names")] + s[s.index("    const int n_train_jobs"):]
    s=s[:s.index('        else {\n            const int ai = kind - 5;')] + s[s.index('    }\n    std::cout << "[E3+E5] Training'):]
    s=s.replace('n_seeds * 11','n_seeds * 5').replace('job / 11','job / 5').replace('job % 11','job % 5')
    for old,new in [('n_seeds * 16','n_seeds * 14'),('job / 16','job / 14'),('job % 16','job % 14'),('1000 + si','seed0 + si'),('[E3+E5]','[E3]'),('"evaluator.hpp"','"measure.hpp"\n#include "project.hpp"')]:
        assert old in s
        s=s.replace(old,new)
    s=replace(s,'    int n_seeds = 10;', '    const int seed0=std::stoi(argv[1]);\n    int n_seeds = 10;')
    s=replace(s,'ec.bonferroni_M = n_seeds * 40;', 'ec.bonferroni_M = std::stoi(argv[2]);')
    s=replace(s,'    const int n_train_jobs', '    int completed=0;\n    const int n_train_jobs')
    s=replace(s,'    }\n    std::cout << "[E3] Training', """
        #pragma omp critical
        { std::cout<<"train "<<++completed<<"/"<<n_train_jobs<<" | "<<omp_get_wtime()-start<<"s"<<std::endl; }
    }
    std::cout << "[E3] Training""")
    s=replace(s,'    auto t_start =', '    const double start=omp_get_wtime();\n    auto t_start =')
    s=s.replace('std::setprecision(10)','std::setprecision(16)')
    s+=r"""
        } else {
            int variant=mi-9;
            const auto& f=fsp_main[si];
            r.exp="E3";r.scenario="main";r.method=defense::label(variant);
            if(variant!=defense::Prior) {
                r.train_episodes=f.used_episodes;r.rounds=f.rounds;r.selected_round=f.selected_round_D;
                r.train_hiD=f.hiD_min;r.table_rows=f.deployed_def.size();
            }
            defense::Adapter policy(main_cfg,f.deployed_def,variant);
            r.ev=evaluate_defender(main_cfg, seed, ec, ref,policy,att_pool);
            policy.save(out_dir+"/"+r.method+"_"+std::to_string(seed)+".csv");
        }
        r.ev.worst_attacker="withheld";
        eval_out[job]=std::move(r);
        #pragma omp critical
        { std::cout<<"eval "<<++completed-n_train_jobs<<"/"<<n_eval_jobs<<" | "<<omp_get_wtime()-start<<"s"<<std::endl; }
    }
    write_rows_csv(out_dir+"/raw.csv",eval_out);
    std::ofstream pf(out_dir+"/common.csv");
    pf<<"seed,method,scenario,N,loss,loss_se,brake,stop,false_sw,cool_hit,accepted,unfinished,actions,short,long,fallback,d2,d3,p95_2,p95_3\n"<<std::setprecision(16);
    for (const auto& row:eval_out) for(int j=0;j<7;j++) {
        const auto &v=row.ev.panel[j];
        pf<<row.seed<<","<<row.method<<","<<j<<","<<ec.N_eval_lo<<","<<v.loss_mean<<","<<v.loss_se<<","
          <<v.brake<<","<<v.stop<<","<<v.false_sw<<","<<v.cool_hit<<","<<v.accepted<<","<<v.unfinished<<","
          <<v.def_actions<<","<<v.def_S<<","<<v.def_L<<","<<v.fallback_rate<<","<<v.d2<<","<<v.d3<<","
          <<v.p95_2<<","<<v.p95_3<<"\n";
    }
    std::ofstream rf(out_dir+"/reference.csv");
    rf<<"seed,n,mean,low\n"<<std::setprecision(16);
    for(int i=0;i<n_seeds;i++)rf<<seed0+i<<","<<main_refs[i].N_ref<<","<<main_refs[i].J0_mean<<","<<main_refs[i].J0_low<<"\n";
    return (pf&&rf)?0:1;
}
"""
    return s,ev
def execute(args):
    assert 1<=args.threads<=16
    d=Path('results')/args.name
    d.mkdir(parents=True,exist_ok=True)
    if (d/'ok.json').exists(): raise FileExistsError('Choose an unused output name')
    s,ev=generate()
    info={p.name:sha(p) for p in [*source.glob('*.hpp'),source/'run_tierB.cpp',here/'project.hpp',here/'run.py']}
    settings=dict(algorithms=14,primary='FSP_Project',seeds=args.seeds,start=args.start,
                  train=8000000,high=600000,low=30000,ref=150000,family=args.family,hashes=info)
    (d/'plan.json').write_text(json.dumps(settings,indent=2))
    with tempfile.TemporaryDirectory(dir='.',prefix='build_') as tmp:
        build=Path(tmp).relative_to(here) if Path(tmp).is_absolute() else Path(tmp)
        (build/'driver.cpp').write_text(s,encoding='utf8')
        (build/'measure.hpp').write_text(ev,encoding='utf8')
        o=build/'run.o';exe=build/'run.exe'
        cmd=['g++','-pipe','-std=c++17','-O3','-march=native','-ffp-contract=off','-fopenmp','-I../src','-I.','-c',str(build/'driver.cpp'),'-o',str(o)]
        sp.run(cmd,check=True)
        sp.run(['g++','-pipe','-fopenmp',str(o),'-o',str(exe)],check=True)
        with (d/'progress.log').open('w') as f:
            sp.run([str(exe),str(args.start),str(args.family),'--seeds',str(args.seeds),'--threads',str(args.threads),'--out',str(d)],stdout=f,check=True)
    for p,n in [('raw',14),('common',98),('reference',1)]:
        assert len((d/(p+'.csv')).read_text().splitlines())==1+n*args.seeds
    (d/'ok.json').write_text(json.dumps({f.name:sha(f) for f in d.glob('*.csv')},indent=2))
    print(d,'done')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--threads',type=int,default=13)
    a.add_argument('--name',default='confirm')
    a.add_argument('--start',type=int,default=4100)
    a.add_argument('--seeds',type=int,default=20)
    a.add_argument('--family',type=int,default=800)
    execute(a.parse_args())
