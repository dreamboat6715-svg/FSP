#pragma once
#include "project.hpp"
namespace defense {
enum FinalVariant {Balance, CareOnly, Efficient, Weighted, FixedRate, Screen, OriginalProjection, Rule7};
inline const char* final_name(int i) {
    const char* names[]={"FSP_Balance","FSP_Care","FSP_Efficient","FSP_Mixed","Rule_Fixed","FSP_Screen","FSP_Project","Rule_Prior"};
    return names[i];
}
struct FinalAdapter {
    Adapter base;
    int variant;
    double vote;
    FinalAdapter(const Config& c,const DefPolicyTable& t,int k):base(c,t,(k==FixedRate||k==Rule7)?Prior:Projected),variant(k){
        double s=0;
        for(auto x:base.votes[1])s+=x;
        vote=s?base.votes[1][1]/s:0.;
    }
    bool trained() const {return variant!=FixedRate&&variant!=Rule7;}
    double admission()const {
        if(variant==FixedRate)return .595;
        if(variant==Weighted)return vote;
        if(variant==Balance)return .8*.59+.2*vote;
        if(variant==CareOnly)return 0;
        return 1;
    }
    struct Run {
        const FinalAdapter& policy;
        FastRNG& rng;
        int previous_flag=0;
        int operator()(int n,const DefObs& o) {
            if(o.mask==1)return 0;
            int v=policy.variant, x=o.flag[0];
            if(v==OriginalProjection||v==Rule7)return policy.base.act(n,o,1);
            if(n==1) {
                previous_flag=x;
                if(v==CareOnly && x!=2)return 0;
                if(x==1 && (v==Weighted||((v==Balance||v==FixedRate)&&!o.flag[1])))
                    return (o.mask&2) && rng.uniform01()<policy.admission()?1:0;
                if(v==Efficient && x==0 && o.flag[1] && (o.mask&8))return 3;
                return policy.base.act(n,o,1);
            }
            // Reject a repeated trigger on the same persistent stale indication.
            if(x==2 && previous_flag!=2 && o.phase[0]==0 && (o.mask&2))return 1;
            if(x==0 && previous_flag==0 && o.flag[1]==2 && o.phase[1]==0 && (o.mask&8))return 3;
            return 0;
        }
    };
    Run operator()(FastRNG& rng,int*,int*)const{return Run{*this,rng};}
    void save(const std::string& path)const {
        std::ofstream f(path);
        f<<"flag0,flag1,pooled_vote,p_idle,p_S0,p_S1\n"<<std::setprecision(16);
        DefObs x;x.mask=31;FastRNG r(23);
        for(int a=0;a<3;a++)for(int b=0;b<3;b++){
            x.flag[0]=a;x.flag[1]=b;
            Run t{*this,r};int selected=t(1,x);
            double p0=selected==1?1.:0.,p1=selected==3?1.:0.;
            if(a==1 && (variant==Weighted||(!b&&(variant==Balance||variant==FixedRate))))p0=admission();
            f<<a<<','<<b<<','<<vote<<','<<1-p0-p1<<','<<p0<<','<<p1<<'\n';
        }
    }
};
}
