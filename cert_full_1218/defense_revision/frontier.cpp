#include <omp.h>
#include <array>
#include <fstream>
#include <iomanip>
#include <map>
#include <vector>
#include <stdexcept>
#include "../src/heuristics.hpp"
// Enumerate only legal DEFENSE decisions. The caller supplies no disturbances.
// The six built-in regression fixtures and the empty fixture are left unchanged.
using namespace cbtc;
struct Acc {
    long long n=0,br=0,stop=0,fs=0,cool=0,un=0,actions=0;
    double loss=0;
    void record(const EpisodeResult& x,double base) {
        ++n;loss+=x.J-base;br+=x.brake;stop+=x.stop;
        fs+=x.false_sw;cool+=x.cool_hit;un+=x.unfinished;actions+=x.def_actions;
    }
};
using Addr=std::array<U64,4>;
int main() {
    Config c;c.T=4;c.att_end_time=45;c.att_budget2=8;
    const int N=30000;
    std::array<std::map<Addr,Acc>,14> batch;
    #pragma omp parallel for schedule(dynamic,1) num_threads(2)
    for(int ix=0;ix<14;++ix){
        const int fixture=ix%7;
        for(int i=0;i<N;++i) {
            const U64 rng=make_key(120,3275+ix/7,i);
            const double base=simulate_baseline(c,rng).J;
            int count=0;
            for(int a=0;a<5;++a){
                int active=31;
                for(int b=0;b<5;b++) {
                    if(!(active&(1<<b)))continue;
                    Addr idx{};
                    auto agent=[&](int n,const DefObs& o) {
                        if(n==1){
                            if(o.mask!=31)throw std::logic_error("first action mask");
                            idx[0]=encode_def_symbol(c,o,0);idx[1]=a;return a;
                        }
                        if(n==2){
                            active=o.mask;
                            idx[2]=encode_def_symbol(c,o,a);idx[3]=b;return b;
                        }
                        if(o.mask!=1)throw std::logic_error("unexpected free action");
                        return 0;
                    };
                    EpisodeResult x;
                    if(fixture==6)x=simulate(c,rng,agent,[](int,const AttObs&){return 0;});
                    else x=simulate(c,rng,agent,ScriptedAttacker{c,fixture,false});
                    ++count;batch[ix][idx].record(x,base);
                }
            }
            if(count!=17)throw std::logic_error("enumeration incomplete");
        }
    }
    std::ofstream f("frontier_raw.csv");
    f<<"sample,scenario,h1,a,h2,b,n,loss,brake,stop,false_sw,cool_hit,unfinished,actions\n"<<std::setprecision(17);
    for(int i=0;i<14;i++)for(auto& pair:batch[i]){
        const auto& k=pair.first;const Acc& x=pair.second;
        f<<3275+i/7<<","<<i%7<<","<<k[0]<<","<<k[1]<<","<<k[2]<<","<<k[3]<<","<<x.n<<","<<x.loss<<","
         <<x.br<<","<<x.stop<<","<<x.fs<<","<<x.cool<<","<<x.un<<","<<x.actions<<"\n";
    }
}
