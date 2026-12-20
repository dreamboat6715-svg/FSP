#include "../src/evaluator.hpp"
#include <fstream>
#include <iostream>
#include <omp.h>
#include <iomanip>
using namespace cbtc;
// Feasibility study of causal short-window priors. No policy uses scenario id.
struct Prior {
    int k; int prev=0;
    int operator()(int n,const DefObs& o) {
        if(o.mask==1) return 0;
        int a=0;
        if(o.flag[0]==2 && o.phase[0]==0) a=1;
        else if(o.flag[1]==2 && o.phase[1]==0 && !(k&16)) a=3;
        else if(o.flag[0]==1 && o.phase[0]==0 && (k&4)) a=1;
        else if(o.flag[1]==1 && o.phase[1]==0 && (k&8)) a=3;
        else if(n==1 && !o.flag[0] && !o.flag[1]) a=(k&3)==3 ? 3 : (k&3);
        if(!(o.mask&(1<<a))) a=0;
        return prev=a;
    }
};
int main(){
    Config c; c.T=4; c.att_end_time=45; c.att_budget2=8;
    EvalConfig ec;ec.N_eval_lo=10000;ec.N_orlc_hi=125000;ec.N_ref_J0=150000;ec.bonferroni_M=400; ec.stream_base=144;
    const int seed=3190;
    auto ref=estimate_baseline_ref(c,seed,ec);
    std::ofstream f("prior.csv");
    f<<"prior,W,hi,brake,stop,fs,cool,unfinished,normal,normal_fs,nominal,mean,s1,s2,s3\n";
    #pragma omp parallel for schedule(dynamic) num_threads(10)
    for(int i=0;i<32;i++){
        auto v=evaluate_defender(c,seed,ec,ref,[i](FastRNG&,int*,int*){return Prior{i};});
        #pragma omp critical
        {
          f<<std::setprecision(12)<<i<<","<<v.W_est<<","<<v.W_hi<<","<<v.brake<<","<<v.stop<<","<<v.false_sw<<","<<v.cool_hit<<","<<v.unfinished<<","<<v.idle_loss<<","<<v.idle_false_sw<<","<<v.nominal_loss<<","<<v.script_mean_loss<<","<<v.slotlock_loss<<","<<v.delay_loss<<","<<v.link2_loss<<std::endl;
        }
    }
}
