#include "balance.hpp"
#include <iostream>
#include <cassert>
using namespace defense;
int main(){
    Config c;c.T=4;c.att_end_time=45;
    DefPolicyTable tbl(5);
    DefObs z;
    auto root=tbl.get_or_create(1,encode_def_symbol(c,z,0));
    for(int i=0;i<3;i++)for(int j=0;j<3;j++){
        DefObs w;w.flag[0]=i;w.flag[1]=j;w.mask=31;
        auto nd=tbl.get_or_create(root,encode_def_symbol(c,w,0));
        tbl.add_weight(nd,0,17.0);
        tbl.add_weight(nd,1,33.0);
    }
    int cases=0;
    for(int v=0;v<8;v++){
        FinalAdapter a(c,tbl,v);
        FastRNG rng(911);
        for(int i=0;i<9;i++)for(int j=0;j<9;j++)for(int h=0;h<16;h++){
            auto f=a(rng,nullptr,nullptr);
            DefObs o;
            assert(!f(0,o));o.mask=31;o.flag[0]=i/3;o.flag[1]=i%3;
            int k=f(1,o);
            assert(k==0||k==1||k==3);
            o.flag[0]=j/3;o.flag[1]=j%3;o.phase[0]=h/4;o.phase[1]=h%4;
            k=f(2,o);
            if(k)assert((k==1||k==3) && o.phase[k/2]==0 && o.flag[k/2]==2);
            o.mask=1;assert(!f(3,o));cases++;
        }
        DefObs o;o.mask=31;o.flag[0]=1;
        int d=0;
        for(int i=0;i<200000;i++){
            auto p=a(rng,nullptr,nullptr);
            d+=p(1,o)==1;
        }
        double desired=v==Balance?.8*.59+.2*.66:(v==CareOnly?0:(v==FixedRate?.595:(v==Weighted?.66:1)));
        assert(std::abs(d/200000.-desired)<.004);
        assert(std::abs(a.admission()-desired)<1.e-10);
    }
    std::cout<<"Passed "<<cases<<" two-slot cases and eight 200000-draw frequency checks\n";
}
