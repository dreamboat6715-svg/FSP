// Compiled twice, once on the user's pristine fixture, once on the instrumented copy.
#include "heuristics.hpp"
#include "one.hpp"
#include <cassert>
#include <iostream>
#include <string>
#include <cstring>
using namespace cbtc;
int main(){
    Config c;c.T=4;c.att_budget2=8;c.att_end_time=45;
    U64 check=0;
    auto mix=[&](double v){U64 w;std::memcpy(&w,&v,8);check=splitmix64(check^w);};
    int count=0;
#ifdef AUDITED
    score::Counts sum;
    int end_alert=0,multi=0,clean=0;
    // Unit-level edge cases without changing a simulation.
    {
        score::Trace e{};e.positive=1;e.launched=2;e.returned=e.valid=e.alerts=2;
        score::Counts m;m.add(e);
        assert(m.attacked==1 && m.alarm==1 && !m.hit && m.fp==1 && m.mismatch==1);
        e.positive=e.launched=e.proof=2;
        m.add(e);assert(m.hit==1 && m.blocked==2 && m.accepted==0);
        e.valid=e.alerts=0;m.add(e);
        assert(m.invalid==1 && m.hit==1 && m.alarm==2);
        e.returned=0;m.add(e);assert(m.late==1 && m.hit==1);
    }
#endif
    for(int u=0;u<7;u++)for(int i=0;i<600;i++){
        U64 rng=make_key(146,6441,i);
        for(int a=0;a<=4;a++)for(int b=0;b<=4;b++){
            if((a==2||a==4)&&b)continue;
            auto d=[&](int n,const DefObs& o){
                int chosen=n==1?a:n==2?b:0;
                assert(o.mask&(1<<chosen));mix(encode_def_symbol(c,o,n==2?a:n==3?b:0));
                return chosen;
            };
            EpisodeResult r;
            if(u==6)r=simulate(c,rng,d,[](int,const AttObs&){return 0;});
            else r=simulate(c,rng,d,ScriptedAttacker{c,u,false});
            mix(r.J);mix(r.brake);mix(r.stop);mix(r.false_sw);mix(r.cool_hit);mix(r.accepted);
            mix(r.unfinished);mix(r.def_actions);mix(r.def_S);mix(r.def_L);mix(r.att_actions);
            mix(r.att_used_budget2);mix(r.last_beta);
            for(double value:r.completion)mix(value);
            ++count;
#ifdef AUDITED
            const auto& t=r.audit;
            using score::Counts;
            assert(Counts::pop(t.positive)==r.att_actions && Counts::pop(t.jobs_long)==r.def_L);
            assert(Counts::pop(t.launched)==r.def_actions && Counts::pop(t.accepted)==r.accepted);
            assert(t.returned==t.launched && (t.alerts&~t.valid)==0 && (t.valid&~t.returned)==0);
            assert((t.accepted&~t.alerts)==0 && (t.proof&~t.launched)==0);
            assert((t.launched&~15u)==0 && (t.positive&~63u)==0);
            if(u==6){assert(t.positive==0 && t.proof==0);clean+=t.alerts!=0;}
            if(a==0 && b==0)assert(!t.proof && !t.alerts && !t.launched);
            if((b==2||b==4)&&(t.alerts&12u))end_alert++;
            if(Counts::pop(t.alerts&t.proof)>1)multi++;
            sum.add(t);
#endif
        }
    }
    assert(count==71400);
    std::cout<<count<<" "<<check<<"\n";
#ifdef AUDITED
    assert(sum.blocked>0 && sum.invalid>0 && sum.hit>0 && end_alert && multi && clean);
    std::cout<<"tail "<<end_alert<<" multi "<<multi<<" benign "<<clean<<" blocked "<<sum.blocked<<" invalid "<<sum.invalid<<"\n";
    DefPolicyTable trained(5);DefObs first{};
    auto row=trained.get_or_create(1,encode_def_symbol(c,first,0));
    first.mask=31;
    auto k=trained.get_or_create(row,encode_def_symbol(c,first,0));
    trained.set_pure(k,1);
    single::Policy full(c,trained,true), flat(c,trained,false);
    auto idx=single::index_of(encode_def_symbol(c,first,0),0);
    assert(full.table.at(idx)[1]>flat.table.at(idx)[1]);
    for(auto& item:full.table){
        assert(std::abs(std::accumulate(item.second.begin(),item.second.end(),0.)-1.)<1e-10);
        assert(*std::min_element(item.second.begin(),item.second.end())>=0.);
    }
    for(int i=0;i<5000;i++){
        FastRNG rs(i+1),rt(i+1);auto p=full(rs,nullptr,nullptr),q=full(rt,nullptr,nullptr);
        DefObs s{};assert(!p(0,s)&&!q(0,s));s.mask=31;s.flag[0]=i%3;s.flag[1]=i/3%3;
        DefObs z=s;z.score[0]=.96;z.age[1]=123.;z.margin[0]=-1.;z.width[0]=44.;z.downstream[0]=2;
        int a=p(1,s);assert(a==q(1,z));
        s.flag[0]=z.flag[0]=i/9%3;s.flag[1]=z.flag[1]=i/27%3;
        if(a==2||a==4)s.mask=z.mask=1;
        assert(p(2,s)==q(2,z));
    }
    std::cout<<"checked "<<full.table.size()<<" rows and 5000 paired histories\n";
#endif
}
