#include "observer.hpp"
#include "heuristics.hpp"
#include <cassert>
#include <iostream>
using namespace cbtc;
void test_accounting(){
    evaluation::Record r;
    for(int t=1;t<=41;t++)r.observe(0,t,t<=2);
    r.snapshot(0,1);assert(!r.tagged);
    r.snapshot(0,2);assert(r.tagged);
    r.deliver(0,41,2,true);assert(r.effective&&!r.timely&&r.late_only==1);
    r.observe(0,42,false);r.snapshot(0,2);assert(!r.tagged);
    r.observe(1,42,true);r.snapshot(1,1);
    r.deliver(1,42,3,false);assert(r.invalid==1&&!r.timely);
    r.observe(1,43,false);r.observe(1,44,true);
    r.deliver(1,42,2,false);assert(!r.timely&&r.blocked==1);
    r.snapshot(1,1);r.observe(1,45,true);r.deliver(1,44,2,false);
    assert(r.timely&&r.timely_count==1&&!r.timely_accepted);
    r.snapshot(1,1);r.deliver(1,45,2,true);assert(r.timely_accepted&&r.timely_count==2);
    r.snapshot(2,1);r.deliver(2,45,2,false);assert(r.unmatched==1);
}
void same(const EpisodeResult& a,const EpisodeResult& b){
    assert(a.J==b.J && a.brake==b.brake && a.stop==b.stop && a.false_sw==b.false_sw);
    assert(a.cool_hit==b.cool_hit && a.accepted==b.accepted && a.unfinished==b.unfinished);
    assert(a.def_actions==b.def_actions && a.att_actions==b.att_actions && a.def_S==b.def_S);
    assert(a.def_L==b.def_L && a.att_used_budget2==b.att_used_budget2 && a.last_beta==b.last_beta);
    for(int i=0;i<4;i++)assert(a.completion[i]==b.completion[i]);
}
int main(){
    test_accounting();
    for(int variant=0;variant<4;variant++){
        Config c;c.T=variant==3?4:4+variant;c.def_bins=variant==3?5:3;
        c.att_end_time=60.-60./c.T;c.att_budget2=8;
        evaluation::Stats sum;
        int count=0;
        for(int u=0;u<=6;u++)for(int i=0;i<1000;i++){
            U64 w=make_key(151,9620+variant,i);
            auto replay=[&](auto left,auto right){
                auto empty=[](int,const AttObs&){return 0;};
                evaluation::Record r;
                EpisodeResult a,b;
                if(u==6){
                    a=simulate(c,w,left,empty);b=observed(r,c,w,right,empty);
                    assert(!r.attempted&&!r.harm&&!r.timely&&!r.effective);
                }else{
                    a=simulate(c,w,left,ScriptedAttacker{c,u,false});
                    b=observed(r,c,w,right,ScriptedAttacker{c,u,false});
                }
                same(a,b);
                assert(r.returned==a.def_actions && r.blocked==r.alerts-a.accepted);
                sum.add(r);++count;
            };
            FastRNG p(w),q(w);
            replay(PolicyNoInspect{},PolicyNoInspect{});
            replay(PolicyRandomDef{p},PolicyRandomDef{q});
            replay(PolicyAgeGreedy{c},PolicyAgeGreedy{c});
            replay(PolicyVoIRule{c},PolicyVoIRule{c});
            assert(p.state==q.state);
        }
        std::cout<<c.T<<" "<<c.def_bins<<" "<<count<<" "<<sum.alerts<<" "<<sum.timely_count<<" "<<sum.unmatched<<" "<<sum.late_only<<" "<<sum.blocked<<" "<<sum.invalid<<"\n";
    }
}
