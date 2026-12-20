"""Passive accounting in a private temporary copy of the local four-period model."""
import os,sys,shutil,subprocess as sp,hashlib,json,tempfile
from pathlib import Path
here=Path(__file__).resolve().parent
os.chdir(here)
old=here.parent/'defense_revision'
source=here.parent/'src'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def once(text,before,after):
    assert text.count(before)==1,before
    return text.replace(before,after)
def prepare(d):
    for f in source.glob("*.hpp"):shutil.copyfile(f,d/f.name)
    sim=(source/'sim.hpp').read_text(encoding='utf-8-sig')
    sim=once(sim,'struct EpisodeResult {','struct EpisodeResult {\n    score::Trace audit;')
    sim=once(sim,'    EpisodeResult res;', '    EpisodeResult res;\n    unsigned long long evidence[MAX_M]{};')
    sim=once(sim,'        if (accept) {',"""        {
            const unsigned slot=score::Trace::bit(job.n,job.j);
            res.audit.returned|=slot;
            if(job.answer==1||job.answer==2)res.audit.valid|=slot;
            if(job.answer==2)res.audit.alerts|=slot;
            if(accept)res.audit.accepted|=slot;
        }
        if (accept) {""")
    sim=once(sim,'                x.transmit(t, k, tr[j]);',"""                // Effective evidence, after the simulator's channel and service overrides.
                const bool tagged=k==LinkKind::Gap || k==LinkKind::Late || k==LinkKind::Duplicate || k==LinkKind::Monitor;
                evidence[j]=(evidence[j]<<1)|static_cast<unsigned long long>(tagged);
                x.transmit(t, k, tr[j]);""")
    sim=once(sim,'        // Simultaneous policy invocation',"""        if(n>0 && active_att>0)res.audit.positive|=score::Trace::bit(n,att_link(active_att));
        // Simultaneous policy invocation""")
    sim=once(sim,'            const double f_tick =',"""            const unsigned slot=score::Trace::bit(n,j);
            res.audit.launched|=slot;
            if(m==2)res.audit.jobs_long|=slot;
            if(evidence[j]&((1ULL<<(m==1?8:40))-1))res.audit.proof|=slot;
            const double f_tick =""")
    (d/'sim.hpp').write_text('#include "audit.hpp"\n'+sim,encoding='utf8')
    for name in ('balance.hpp','project.hpp'):
        shutil.copyfile(old/name,d/name)
    return sim
def build(d,body,name):
    assert d.is_relative_to(here)
    p=d.relative_to(here)
    (p/(name+'.cpp')).write_text(body,encoding='utf8')
    sp.run(['g++','-pipe','-I.','-std=c++17','-O3','-march=native','-ffp-contract=off','-fopenmp','-c',p/(name+'.cpp'),'-o',p/(name+'.o')],check=True)
    sp.run(['g++','-pipe','-fopenmp',p/(name+'.o'),'-o',p/(name+'.exe')],check=True)
    return p/(name+'.exe')
def development():
    # Only the defender paths and aggregate data are used for fitting.
    body=(old/'frontier.cpp').read_text(encoding='utf8').replace('../src/','')
    body=once(body,'    double loss=0;', '    score::Counts audit;\n    double loss=0;')
    body=once(body,'++n;loss+=','audit.add(x.audit);++n;loss+=')
    body=once(body,'unfinished,actions\\n','unfinished,actions,"<<score::Counts::names()<<"\\n')
    body=once(body,'<<x.actions<<"\\n"', '<<x.actions<<","<<x.audit<<"\\n"')
    body=body.replace('3275','6370').replace('num_threads(2)','num_threads(10)').replace('frontier_raw.csv','development.csv')
    with tempfile.TemporaryDirectory(dir=here,prefix='build_') as t:
        d=Path(t);prepare(d)
        sp.run([str(build(d,body,'dev'))],check=True)
if __name__=='__main__':development()
