#include "project.hpp"
#include <cassert>
#include <iostream>
using namespace cbtc;
using namespace defense;
int main(){
    Config c;c.T=4;c.att_end_time=45;
    DefObs z;
    DefPolicyTable t(5);
    U32 root=t.get_or_create(1,encode_def_symbol(c,z,0));
    for(int i=0;i<3;i++)for(int j=0;j<3;j++){
        DefObs x;x.mask=31;x.flag[0]=i;x.flag[1]=j;
        auto row=t.get_or_create(root,encode_def_symbol(c,x,0));
        t.add_weight(row,i==0?1:(i==1?3:0),40);
    }
    Adapter plan(c,t,Projected),prior(c,t,Prior),local(c,t,Local),quiet(c,t,Quiet);
    for(int i=0;i<3;i++)for(int j=0;j<3;j++){
        DefObs x;x.mask=31;x.flag[0]=i;x.flag[1]=j;
        FastRNG r(7);
        auto pol=plan(r,nullptr,nullptr);
        assert(pol(0,z)==0);
        const int expected=i==0?1:(i==1?3:0);
        assert(pol(1,x)==expected);
        assert(prior.act(1,x,0)==1);
        if(!i)assert(quiet.act(1,x,0)==0);
        x.age[0]=99.;x.score[1]=.99;x.margin[0]=-32.;x.downstream[0]=1;
        assert(plan.act(1,x,0)==expected);
        auto test=local(r,nullptr,nullptr);
        assert(!test(0,z));assert(test(1,x)==expected);
        for(int a=0;a<4;a++)for(int b=0;b<4;b++){
            x.phase[0]=a;x.phase[1]=b;
            for(int mask=1;mask<=31;mask+=2) {
                x.mask=mask;int v=plan.act(2,x,0);
                assert(mask&(1<<v));
                if(v)assert(v%2==1&&x.phase[v/2]==0&&x.flag[v/2]==2);
            }
        }
    }
    c.T=5;
    bool rejected=false;
    try{Adapter invalid(c,t,Projected);}catch(const std::logic_error&){rejected=true;}
    assert(rejected);
    std::cout<<"Passed: nine vote states, 2304 final-slot cases, information masks, scope\n";
}
