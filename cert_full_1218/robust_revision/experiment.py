"""Re-run the local synthetic benchmark with its native defender and passive outcome logging."""
import csv,hashlib,json,os,sys,subprocess as sp,tempfile,time,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
parent=root.parent
source=parent/'src'
legacy=parent/'defense_revision'
sys.path.insert(0,str(legacy))
import run as standard
os.chdir(root)
once=standard.replace
sha=standard.sha
panels=[('T4_L3',4,3,9200),('T5_L3',5,3,9300),('T6_L3',6,3,9400),('T4_L5',4,5,9500)]
methods=['B0_NoInspect','B1_Random','B2_AgeGreedy','B3_VoIRule','B4_NominalBR','B5_MixBR','B6_FSP_Q','B7_OS_MCCFR','Cert_FSP','B5_TrainOnly','A4_LastRound']
def inputs():
    fs=[*source.glob('*.hpp'),source/'run_tierB.cpp',legacy/'run.py',root/'experiment.py',root/'metric.hpp']
    return {f.relative_to(parent).as_posix():sha(f) for f in fs}
def data_spec():
    return dict(primary='Cert_FSP',endpoint='W_est',primary_panel='T4_L3',panels=panels,methods=methods,
        paired_methods=methods[:8],train=8000000,seeds=20,high=1200000,lower=60000,k=10,reference=300000,
        M=1760,alpha=.05,bootstrap=20000,tests='32 two-sided sign tests for W_est; Holm across all four panels',
        heldout=[3,4],train_only=[0,1,5],separate=[2],idle=6,excluded_from_holdout=['B5_MixBR'],
        extra=['B5_TrainOnly','A4_LastRound'],deployed='native selected-round table, no projection or tuning',
        timely='Returned alert with harmful evidence at launch and uninterrupted effective harm on that link until the return. Count once per affected episode.',
        source=inputs())
def instrument():
    s=standard.read('sim.hpp')
    # Compile an observed copy of the episode only for disjoint evaluation, never for training.
    f=s[s.index('template <class DefPolicy, class AttPolicy>\nEpisodeResult simulate('):s.index('// Baseline idle trajectory')]
    f=once(f,'EpisodeResult simulate(', 'EpisodeResult observed(evaluation::Record& audit,')
    f=once(f,'        if (accept) {','        audit.deliver(job.j,job.n*step,job.answer,accept);\n        if (accept) {')
    f=once(f,'                x.transmit(t, k, tr[j]);','                audit.observe(j,t,k==LinkKind::Gap || k==LinkKind::Late);\n                x.transmit(t, k, tr[j]);')
    f=once(f,'            const double f_tick =','            audit.snapshot(j,m);\n            const double f_tick =')
    f=once(f,'    return res;', '    audit.attempted=(res.att_actions>0);\n    return res;')
    return '#pragma once\n#include "metric.hpp"\n#include "sim.hpp"\nnamespace cbtc {\n'+f+'\n}\n'
def sources():
    s,ev=standard.generate()
    s=once(s,'#include "project.hpp"','')
    s=once(s,'    const Config main_cfg = make_main_tierB_config(main_T, att_budget2);',
        '    Config main_cfg = make_main_tierB_config(main_T, att_budget2);\n    main_cfg.def_bins=std::stoi(argv[3]);')
    s=once(s,'    int completed=0;', '    std::vector<DefPolicyTable> split_main(n_seeds);\n    int completed=0;')
    for expr in ('n_seeds * ','job / ','job % '):
        s=once(s,expr+'5;',expr+'6;')
        s=once(s,expr+'14;',expr+'11;')
    s=once(s,'        if (kind == 0) fsp_main[si]', '''        if (kind==5) split_main[si]=train_fixed_attacker_br(main_cfg,seed,train_budget,true,true);
        else if (kind == 0) fsp_main[si]''')
    core=standard.read('baselines_game.hpp')
    core=once(core,'long long budget, bool mix_six) {','long long budget, bool mix_six, bool restricted=false) {')
    core=once(core,'        const int sid = mix_six ? rng.choice(NUM_SCRIPT_ATTACKS) : 0;',
                '        constexpr int train_ids[3]={0,1,5};\n        const int sid = restricted ? train_ids[rng.choice(3)] : (mix_six ? rng.choice(NUM_SCRIPT_ATTACKS) : 0);')
    s=s[:s.index('            int variant=mi-9;')]+r'''            r.exp="audit";r.scenario="main";
            const auto& f=fsp_main[si];
            if(mi==9){
                r.method="B5_TrainOnly";r.train_episodes=train_budget;r.rounds=1;
                r.table_rows=split_main[si].size();
                r.ev=evaluate_def_table(main_cfg,seed,ec,ref,split_main[si],att_pool);
            } else {
                r.method="A4_LastRound";r.train_episodes=f.used_episodes;r.rounds=f.rounds;
                r.selected_round=f.rounds;r.table_rows=f.last_def.size();
                r.ev=evaluate_def_table(main_cfg,seed,ec,ref,f.last_def,att_pool);
            }
        }
'''+s[s.index('        r.ev.worst_attacker="withheld";'):]
    s=once(s,'    std::vector<RowOut> all_rows;',r'''    std::ofstream cv(out_dir+"/rounds.csv");
    cv<<"seed,round,episodes,nD,nA,widthD,widthA,hiD_min,hiA_min,B_out,histD,histA,maxD,maxA,selected_round\n"<<std::setprecision(17);
    for(int si=0;si<n_seeds;si++){
        const auto& x=fsp_main[si];
        for(const auto& v:x.curve){
            cv<<seed0+si<<","<<v.round<<","<<v.episodes<<","<<v.nD<<","<<v.nA<<","<<v.widthD<<","<<v.widthA<<","<<v.hiD_min<<","<<v.hiA_min<<","<<v.B_out<<","<<v.histD<<","<<v.histA<<","<<v.max_supD<<","<<v.max_supA<<","<<v.selected_round<<"\n";
        }
    }
    cv.close();
    std::vector<RowOut> all_rows;''')
    ev=once(ev,'#include "sim.hpp"','#include "observer.hpp"')
    ev=once(ev,'struct AttackerEvalStats {','struct AttackerEvalStats {\n    evaluation::Stats audit;')
    ev=once(ev,'struct PolicyEvalSummary {','struct PolicyEvalSummary {\n    evaluation::Stats audit;\n    double prefix=1.;')
    ev=once(ev,'        const EpisodeResult r = simulate(cfg, fkey, def_pol, att_pol);',
        '        evaluation::Record rec;\n        const EpisodeResult r = observed(rec,cfg, fkey, def_pol, att_pol);\n        st.audit.add(rec);')
    ev=once(ev,'    out.W_est = best_it->loss_mean;', '    out.audit=best_it->audit;\n    out.W_est = best_it->loss_mean;')
    ev=once(ev,'        att_orlc.sample_attacker(fkey, def_pol);',
        '        att_orlc.sample_attacker(fkey, def_pol);\n        if(i+1==ec.N_orlc_hi/2)out.prefix=att_orlc.min_hi;')
    s=once(s,'p95_2,p95_3\\n"<<std::setprecision(16);','p95_2,p95_3,"<<evaluation::Stats::header()<<"\\n"<<std::setprecision(16);')
    s=once(s,'<<v.p95_3<<"\\n";','<<v.p95_3<<","<<v.audit<<"\\n";')
    s=once(s,'    return (pf&&rf)?0:1;',r'''    std::ofstream wf(out_dir+"/worst.csv");
    wf<<"seed,method,N,prefix,"<<evaluation::Stats::header()<<"\n"<<std::setprecision(17);
    for(const auto& v:eval_out)wf<<v.seed<<","<<v.method<<","<<ec.N_eval_lo<<","<<v.ev.prefix<<","<<v.ev.audit<<"\n";
    return (pf&&rf&&wf&&cv)?0:1;''')
    return {'driver.cpp':s,'measure.hpp':ev,'observer.hpp':instrument(),'baselines_game.hpp':core}
def compile_local(d,files):
    for f in source.glob('*.hpp'):shutil.copyfile(f,d/f.name)
    for n,txt in files.items():(d/n).write_text(txt,encoding='utf8')
    p=d.relative_to(root)
    sp.run(['g++','-pipe','-O3','-march=native','-ffp-contract=off','-std=c++17','-fopenmp','-I.','-c',p/'driver.cpp','-o',p/'main.o'],check=True)
    sp.run(['g++','-pipe','-fopenmp',p/'main.o','-o',p/'run.exe'],check=True)
    return str(p/'run.exe')
def start():
    assert __debug__
    out=Path('results');out.mkdir(exist_ok=True)
    info=data_spec()
    files=sources()
    with tempfile.TemporaryDirectory(dir=root,prefix='build_') as tk:
        d=Path(tk);exe=compile_local(d,files)
        info['compiled']={n:sha(d/n) for n in files}
        plan=out/'protocol.json'
        text=json.dumps(info,indent=2)
        if plan.exists():assert plan.read_text()==text,'Previously frozen protocol differs'
        else:plan.write_text(text,encoding='utf8')
        for name,nt,bins,seed in panels:
            part=out/name
            if (part/'ok.json').exists():
                for k,h in json.loads((part/'ok.json').read_text()).items():assert sha(part/k)==h
                continue
            part.mkdir(exist_ok=False)
            cmd=[exe,str(seed),str(info['M']),str(bins),'--T',str(nt),'--seeds','20','--threads','14','--out',str(part),
                '--budget','8000000','--eval-hi','1200000','--eval-lo','60000','--ref','300000']
            print(name,'started',time.ctime(),flush=True)
            with (part/'progress.log').open('w') as lf:sp.run(cmd,stdout=lf,check=True)
            for k,n in [('raw',220),('common',1540),('reference',20),('worst',220)]:
                assert len((part/(k+'.csv')).read_text().splitlines())==n+1,k
            assert inputs()==info['source']
            (part/'ok.json').write_text(json.dumps({f.name:sha(f) for f in sorted(part.glob('*.csv'))},indent=2))
            print(name,'complete',time.ctime(),flush=True)
if __name__=='__main__':start()
