#pragma once
#include <array>
#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <string>
#include "encoding.hpp"

// Deployment adapter. Input is only the trained defender's action-count trie,
// causal three-bin observations and the normal feasibility mask.
// No rollout state, scenario labels, simulator clocks or evaluation data.
namespace defense {
using namespace cbtc;
enum Mode {Plurality, Projected, Quiet, Prior, Local};
inline const char* label(int v) {
    const char* names[]={"FSP_Mode","FSP_Project","FSP_Quiet","Rule_Prior","FSP_Local"};
    return names[v];
}
struct Adapter {
    const Config& cfg;
    const DefPolicyTable& raw;
    int mode;
    double votes[3][5]{};
    Adapter(const Config& config,const DefPolicyTable& tbl,int variant)
    :cfg(config),raw(tbl),mode(variant) {
        if (cfg.T!=4||cfg.M!=2||cfg.def_bins!=3||cfg.att_end_time!=45)
            throw std::logic_error("adapter trained for T4 M2 L3 only");
        if(mode==Prior) return;
        DefObs o{};
        U32 root=raw.find_child(1,encode_def_symbol(cfg,o,0));
        o.mask=(1<<cfg.num_def_actions())-1;
        for(int i=0;i<3;i++) for(int j=0;j<3;j++) {
            o.flag[0]=i; o.flag[1]=j;
            U32 row=raw.find_child(root,encode_def_symbol(cfg,o,0));
            if(!row)continue;
            for(int a=0;a<5;a++) votes[i][a]+=raw.nodes[row].w[a];
        }
    }
    // A short check can still leave room for another job. Discount late
    // long jobs by admitting short or idle actions only in the projection.
    int act(int n,const DefObs& o,U32 row)const {
        if(o.mask==1)return 0;
        const auto& nd=raw.nodes[row];
        if(mode==Plurality) {
            int pick=0;
            for(int a=1;a<5;a++)
                if((o.mask&(1<<a)) && nd.w[a]>nd.w[pick])pick=a;
            return pick;
        }
        if(n==1) {
            if(mode==Prior)return 1;
            if(mode==Quiet && o.flag[0]==0)return 0;
            const double* w=mode==Local?nd.w.data():votes[o.flag[0]];
            // Take a short check only when its empirical frequency exceeds
            // uniform. Correct its priority for the number of followers.
            double total=0;
            for(int a=0;a<5;a++)total+=w[a];
            double best=0;
            int pick=0;
            for(int j=0;j<2;j++){
                int a=1+2*j;
                if(!(o.mask&(1<<a)) || o.phase[j])continue;
                double score=(2-j)*(5*w[a]-total);
                if(score>best){best=score;pick=a;}
            }
            return pick;
        }
        // At the last available slot, use the upstream-most stale report
        // outside cooldown. A fresh summary alone does not justify a switch.
        for(int j=0;j<2;j++) {
            int a=1+2*j;
            if(o.phase[j]==0 && o.flag[j]==2 && (o.mask&(1<<a)))return a;
        }
        return 0;
    }
    struct Policy {
        const Adapter& plan;
        int* fallback; int* decisions;
        U32 cur=1; int prev=0;
        int operator()(int n,const DefObs& o) {
            if(plan.mode==Plurality||plan.mode==Local)
                cur=plan.raw.find_child(cur,encode_def_symbol(plan.cfg,o,prev));
            if(o.mask!=1) {
                if(decisions)++*decisions;
                bool missing=false;
                if(plan.mode==Plurality||(n==1&&plan.mode==Local))missing=!cur||!plan.raw.nodes[cur].total;
                if(n==1&&(plan.mode==Projected||plan.mode==Quiet)) {
                    double vt=0;
                    for(double x:plan.votes[o.flag[0]])vt+=x;
                    missing=!(vt>0);
                }
                if(fallback&&missing)++*fallback;
            }
            return prev=plan.act(n,o,cur);
        }
    };
    Policy operator()(FastRNG&,int* f,int* d)const{return Policy{*this,f,d};}
    void save(const std::string& path)const {
        std::ofstream f(path);
        f<<"flag0,flag1,idle,S0,L0,S1,L1,chosen\n"<<std::setprecision(15);
        DefObs o{};U32 root=raw.find_child(1,encode_def_symbol(cfg,o,0));
        o.mask=31;
        for(int i=0;i<3;i++)for(int j=0;j<3;j++){
            o.flag[0]=i;o.flag[1]=j;auto row=raw.find_child(root,encode_def_symbol(cfg,o,0));
            f<<i<<","<<j;
            for(int a=0;a<5;a++)f<<","<<raw.nodes[row].w[a];
            f<<","<<act(1,o,row)<<"\n";
        }
    }
};
}
