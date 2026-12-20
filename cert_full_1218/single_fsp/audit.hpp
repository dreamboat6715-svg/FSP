#pragma once
#include <cstdint>
#include <ostream>
// Audit data belong only to the scorer. The policy ABI is unchanged.
namespace score {
struct Trace {
    unsigned launched=0, positive=0, returned=0, valid=0, alerts=0, accepted=0;
    unsigned proof=0, jobs_long=0;
    static unsigned bit(int epoch,int link){return 1u<<(2*(epoch-1)+link);}
};
struct Counts {
    long long attacked=0,hit=0,alarm=0,mismatch=0,attempt_hit=0,valid_hit=0;
    long long jobs=0,returned=0,invalid=0,alerts=0,accepted=0,late=0;
    long long pos=0,tp=0,fp=0,neg=0,total_pos=0,long_jobs=0,win_tp=0,blocked=0;
    static int pop(unsigned x){return __builtin_popcount(x);}
    void add(const Trace &t){
        attacked+=t.positive!=0;hit+=(t.alerts&t.proof)!=0;alarm+=t.alerts!=0;
        mismatch+=(t.alerts&~t.proof)!=0;
        attempt_hit+=(t.launched&t.proof)!=0;valid_hit+=(t.valid&t.proof)!=0;
        jobs+=pop(t.launched);returned+=pop(t.returned);invalid+=pop(t.returned&~t.valid);
        alerts+=pop(t.alerts);accepted+=pop(t.accepted);late+=pop(t.launched&~t.returned);
        pos+=pop(t.positive&15u);neg+=4-pop(t.positive&15u);
        tp+=pop(t.alerts&t.positive&15u);fp+=pop(t.alerts&~t.positive&15u);
        total_pos+=pop(t.positive);long_jobs+=pop(t.jobs_long);win_tp+=pop(t.alerts&t.proof);
        blocked+=pop(t.alerts&~t.accepted);
    }
    static const char* names(){return "attacked,hit,alarm,mismatch,attempt_hit,valid_hit,jobs,returned,invalid,alerts,accepted_n,late,pos,tp,fp,neg,total_pos,long_jobs,win_tp,blocked";}
    friend std::ostream& operator<<(std::ostream& f,const Counts& s){
        return f<<s.attacked<<","<<s.hit<<","<<s.alarm<<","<<s.mismatch<<","<<s.attempt_hit<<","<<s.valid_hit<<","<<s.jobs<<","<<s.returned<<","<<s.invalid<<","<<s.alerts<<","<<s.accepted<<","<<s.late<<","<<s.pos<<","<<s.tp<<","<<s.fp<<","<<s.neg<<","<<s.total_pos<<","<<s.long_jobs<<","<<s.win_tp<<","<<s.blocked;
    }
};
}
