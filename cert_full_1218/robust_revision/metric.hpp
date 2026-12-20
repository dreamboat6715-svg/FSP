#pragma once
#include <cstdint>
#include <ostream>
// Observers never feed back into simulators or policies. Times are half-second ticks.
namespace evaluation {
struct Record {
    int harm=0, attempted=0, alarm=0, timely=0, effective=0, evidence=0;
    int alerts=0, invalid=0, returned=0, blocked=0, timely_count=0, unmatched=0;
    int timely_accepted=0, late_only=0;
    unsigned long long history[3]{};
    int began[3]={-1,-1,-1};
    bool tagged=false;
    void observe(int j,int tick,bool harmful) {
        history[j]=(history[j]<<1)|static_cast<unsigned long long>(harmful);
        if(!harmful)began[j]=-1;
        else {harm=1;if(began[j]<0)began[j]=tick;}
    }
    void snapshot(int j,int m){
        tagged=(history[j]&((1ULL<<(m==1?8:40))-1))!=0;
        evidence|=tagged;
    }
    void deliver(int link,int start,int answer,bool accepted) {
        ++returned;
        if(answer==3)++invalid;
        if(answer!=2)return;
        ++alerts;alarm=1;
        blocked+=!accepted;
        if(!tagged){++unmatched;return;}
        effective=1;
        // Same uninterrupted effective impairment still present at the last report before return.
        if(began[link]<0 || began[link]>start){++late_only;return;}
        timely=1;++timely_count;
        if(accepted)timely_accepted=1;
    }
};
struct Stats {
    long long harm=0,attempted=0,alarm=0,timely=0,effective=0,evidence=0;
    long long alerts=0,invalid=0,returned=0,blocked=0,timely_count=0,unmatched=0;
    long long timely_accepted=0,late_only=0,alarm_without_harm=0;
    void add(const Record& r){
        harm+=r.harm;attempted+=r.attempted;alarm+=r.alarm;timely+=r.timely;
        effective+=r.effective;evidence+=r.evidence;alerts+=r.alerts;invalid+=r.invalid;
        returned+=r.returned;blocked+=r.blocked;timely_count+=r.timely_count;unmatched+=r.unmatched;
        timely_accepted+=r.timely_accepted;late_only+=r.late_only;alarm_without_harm+=r.alarm&&!r.harm;
    }
    static const char* header(){
        return "harm,attempted,alarm,timely,effective,evidence,alerts,invalid,returned,blocked,timely_count,unmatched,timely_accepted,late_only,alarm_without_harm";
    }
    friend std::ostream& operator<<(std::ostream& o,const Stats& t) {
        return o<<t.harm<<","<<t.attempted<<","<<t.alarm<<","<<t.timely<<","<<t.effective<<","<<t.evidence<<","<<t.alerts<<","<<t.invalid<<","<<t.returned<<","<<t.blocked<<","<<t.timely_count<<","<<t.unmatched<<","<<t.timely_accepted<<","<<t.late_only<<","<<t.alarm_without_harm;
    }
};
}
