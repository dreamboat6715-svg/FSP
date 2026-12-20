"""Regression against the unchanged simulator and a direct full-array event counter."""
from experiment import *
def verify():
    f=instrument()
    f=once(f,'    EpisodeResult res;',r'''    EpisodeResult res;
    bool seen[3][121]{};
    int truth_hit=0,truth_alert=0,truth_any=0,truth_alarm=0,truth_actionable=0,truth_evidence=0;
    int seen_alarm=0,invalid=0,returned=0,blocked=0,unmatched=0;
    ''')
    f=once(f,'                x.transmit(t, k, tr[j]);',
        '''                seen[j][t]=(int(k)==1 || int(k)==2);
                truth_any|=seen[j][t];
                x.transmit(t, k, tr[j]);''')
    f=once(f,'            if (!cfg.infinite_tokens) tokens -=',r'''            bool overlap=false;
            for(int v=t;v>=0 && v>t-(m==1?8:40);--v)overlap|=seen[j][v];
            assert(overlap==audit.tagged);
            truth_evidence|=overlap;
            if (!cfg.infinite_tokens) tokens -=''')
    f=once(f,'        x.delivered = job.answer;',r'''        x.delivered = job.answer;
        ++returned;
        if(job.answer==3)++invalid;
        if(job.answer==2){
            ++truth_alarm;
            const int begin=job.n*step;
            bool support=false,all=true;
            for(int s=begin;s>=0 && s>begin-(job.m==1?8:40);--s)support|=seen[job.j][s];
            for(int s=begin;s<=ref_tick;++s)all&=seen[job.j][s];
            unmatched+=!support;
            truth_alert|=support;
            truth_hit+=all;
            if(all&&x.phase(job.U,cfg.cool)==0)truth_actionable=1;
        }''')
    f=once(f,'    return res;',r'''    assert(truth_any==audit.harm && truth_evidence==audit.evidence);
    assert(audit.timely==(truth_hit>0) && audit.timely_count==truth_hit);
    assert(audit.alerts==truth_alarm && audit.invalid==invalid && audit.returned==returned);
    assert(audit.timely_accepted==truth_actionable && truth_alert==audit.effective);
    assert(audit.blocked==truth_alarm-res.accepted && unmatched==audit.unmatched);
    assert(audit.alerts==audit.timely_count+audit.unmatched+audit.late_only);
    return res;''')
    driver=Path('test.cpp').read_text(encoding='utf8')
    with tempfile.TemporaryDirectory(dir=root,prefix='build_test_') as tmp:
        exe=compile_local(Path(tmp),{'observer.hpp':f,'driver.cpp':driver})
        data=sp.check_output([exe],text=True).strip().splitlines()
        checks=[]
        for line in data:
            t,l,n,alarm,hit,unmatched,late,blocked,invalid=map(int,line.split())
            assert n==28000 and min(alarm,hit,unmatched,late,blocked,invalid)>0
            checks.append(dict(T=t,L=l,matched=n,alerts=alarm,timely=hit,unmatched=unmatched,
                               late=late,blocked=blocked,invalid=invalid))
        assert len(checks)==4
        assert len({(c['T'],c['L']) for c in checks})==4
        print(checks)
        out=dict(original_equal=True,array_audit_equal=True,replays=sum(c['matched'] for c in checks),groups=checks)
        Path('observer_check.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':verify()
