#pragma once
#include "encoding.hpp"
#include <array>
#include <sstream>
#include <unordered_map>
#include <fstream>
#include <iomanip>
#include <string>
#include <algorithm>
#include <stdexcept>
#include <cmath>
namespace single {
using namespace cbtc;
using Dist=std::array<double,5>;
struct Entry { U64 h; int first; U64 next; Dist gap; };
inline U64 index_of(U64 first,U64 next){return (first<<32)|next;}
inline std::vector<Entry> read_table(){
    std::ifstream input("prior.csv");
    std::string line;
    std::getline(input,line);
    std::vector<Entry> out;
    while(std::getline(input,line)){
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream st(line);Entry e;double mass;
        st>>e.h>>e.first>>e.next>>mass;
        for(double& g:e.gap)st>>g;
        if(!st || !(mass>0.) || e.h>0xffffffffULL || e.next>0xffffffffULL)throw std::logic_error("invalid prior");
        out.push_back(e);
    }
    if(out.size()!=414)throw std::logic_error("missing or incompatible prior");
    return out;
}
struct Policy {
    const Config& cfg;
    const DefPolicyTable& trained;
    bool learned;
    std::unordered_map<U64,Dist> table;
    static constexpr double temperature=.02, smooth=.1;
    Dist prior(U32 node,int mask) const {
        Dist q{};double total=0;int count=0;
        for(int a=0;a<5;++a)if(mask&(1<<a)){
            ++count;
            if(learned && node)q[a]=trained.nodes[node].w[a];
            total+=q[a];
        }
        for(int a=0;a<5;++a)if(mask&(1<<a))
            q[a]=(total>0?(1.-smooth)*q[a]/total+smooth/count:1./count);
        return q;
    }
    Policy(const Config& cfg,const DefPolicyTable& p,bool use_fsp):cfg(cfg),trained(p),learned(use_fsp){
        if(cfg.T!=4 || cfg.M!=2 || cfg.def_bins!=3 || cfg.att_end_time!=45.)throw std::logic_error("requires four-epoch main setup");
        static const auto values=read_table();
        DefObs start{};
        U32 init=learned?p.find_child(1,encode_def_symbol(cfg,start,0)):0;
        for(auto& e:values){
            U32 k=learned?p.find_child(init,e.h):0;
            if(learned && e.next)k=p.find_child(k,e.next);
            int mask=0;
            for(int a=0;a<5;a++)if(e.gap[a]>=0)mask|=1<<a;
            const auto raw=prior(k,mask);
            auto w=raw;
            double normalizer=0.;
            for(int a=0;a<5;a++){
                if(w[a]>0.)w[a]*=std::exp(-e.gap[a]/temperature);
                normalizer+=w[a];
            }
            if(!(normalizer>0.))throw std::logic_error("zero denominator");
            for(double& v:w)v/=normalizer;
            if(!table.emplace(index_of(e.h,e.next),w).second)throw std::logic_error("nonunique history");
        }
    }
    void save(const std::string& file)const {
        std::ofstream out(file);
        out<<"h1,h2,p0,p1,p2,p3,p4\n"<<std::setprecision(17);
        for(const auto& e:table){
            out<<(e.first>>32)<<","<<(e.first&0xffffffffULL);
            for(double v:e.second)out<<","<<v;
            out<<"\n";
        }
        if(!out)throw std::runtime_error("failed to export defender probabilities");
    }
    struct Run {
        const Policy& p;
        FastRNG& rng;
        int* fallback;int* decisions;
        U32 row=1;int prev=0;U64 first=0;
        int operator()(int n,const DefObs& o){
            auto h=encode_def_symbol(p.cfg,o,prev);
            if(p.learned)row=p.trained.find_child(row,h);
            if(o.mask==1){prev=0;return 0;}
            if(decisions)++*decisions;
            if(n==1)first=h;
            auto at=p.table.find(index_of(first,n==1?0:h));
            if(at==p.table.end() && fallback)++*fallback;
            const auto prob=at==p.table.end()?p.prior(row,o.mask):at->second;
            double r=rng.uniform01();
            int last=-1;
            for(int a=0;a<5;a++)if(prob[a]>0){
                if(!(o.mask&(1<<a)))throw std::logic_error("unavailable action");
                last=a;r-=prob[a];
                if(r<0)return prev=a;
            }
            if(last<0||r>1e-10)throw std::logic_error("invalid distribution");
            return prev=last;
        }
    };
    Run operator()(FastRNG& r,int* fb,int* dec)const{return Run{*this,r,fb,dec};}
};
}
