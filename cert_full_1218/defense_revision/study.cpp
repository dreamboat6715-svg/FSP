#include "../src/evaluator.hpp"
#include "../src/fsp_cert.hpp"
#include <iostream>
#include <iomanip>
#include <fstream>
#include <omp.h>
using namespace cbtc;
// Projection study. Preserve the original observation encoding.
struct Probe {
 const Config& c; const DefPolicyTable& t; int k;
 FastRNG& rng; U32 row=1; int prev=0;
 int operator()(int n,const DefObs& o) {
   row=t.find_child(row,encode_def_symbol(c,o,prev));
   if(o.mask==1)return prev=0;
   auto &nd=t.nodes[row];int a=0;
   if(k<32){
     if(n==1) {
       if(o.flag[0]==2) a=1;
       else if(o.flag[0]==1) a=(k&4)?1:0;
       else a=(k&1)?1:0;
       if(o.flag[1] && o.flag[0]!=2 && (k&8)) a=3;
     }else if(o.flag[0]==2 && !o.phase[0])a=1;
     else if(o.flag[1]==2 && !o.phase[1] && (k&2)) a=3;
     else if(o.flag[0]==1 && !o.phase[0] && (k&16)) a=1;
   }else{
    if(k==32) return prev=t.sample(row,o.mask,rng.uniform01());
    if(k==33){for(int i=1;i<5;i++)if(nd.w[i]>nd.w[a])a=i;}
    else{
      const int u=k-34;
      if(o.flag[0]==2&&!o.phase[0])a=1;
      else if(n==1 && o.flag[0]==1){
         double q=nd.total?nd.w[1]/nd.total:0;
         a=q>=((u%4)*.2)?1:0;
      }else if(n==1 && (u&4))a=1;
      else if(o.flag[1]==2 && !o.phase[1] && (u&8))a=3;
    }
   }
   return prev=a;
 }
};
int main(){
 Config c;c.T=4;c.att_end_time=45;c.att_budget2=8;
 EvalConfig ec;ec.N_eval_lo=10000;ec.N_orlc_hi=150000;ec.N_ref_J0=150000;ec.bonferroni_M=400;ec.stream_base=144;
 int seed=3191;
 auto ref=estimate_baseline_ref(c,seed,ec);
 FspConfig fc;fc.budget=8000000;fc.n0=25000;
 std::ofstream f("probe.csv");
 f<<"k,W,hi,brake,stop,fs,cool,unfinished,normal,normal_fs,nominal,mean,s1,s2,s3\n";
 auto test=[&](const DefPolicyTable& t,int i){
        auto v=evaluate_defender(c,seed,ec,ref,[&](FastRNG& rng,int*,int*){return Probe{c,t,i,rng};});
        #pragma omp critical
        {
          f<<std::setprecision(12)<<i<<","<<v.W_est<<","<<v.W_hi<<","<<v.brake<<","<<v.stop<<","<<v.false_sw<<","<<v.cool_hit<<","<<v.unfinished<<","<<v.idle_loss<<","<<v.idle_false_sw<<","<<v.nominal_loss<<","<<v.script_mean_loss<<","<<v.slotlock_loss<<","<<v.delay_loss<<","<<v.link2_loss<<std::endl;
        }
 };
 DefPolicyTable empty(5);
 #pragma omp parallel num_threads(11)
 {
  #pragma omp single
  {
    #pragma omp task
    {
     auto r=train_cert_fsp(c,seed,fc);auto &t=r.deployed_def;
     std::ofstream h("root.csv");h<<"j,k,idle,s,l,s2,l2\n";
     DefObs z; auto id=t.find_child(1,encode_def_symbol(c,z,0));
     for(int j=0;j<3;j++)for(int k=0;k<3;k++){
       z.flag[0]=j;z.flag[1]=k;z.mask=31;
       const auto &nd=t.nodes[t.find_child(id,encode_def_symbol(c,z,0))];
       h<<j<<","<<k;for(int i=0;i<5;i++)h<<","<<nd.w[i]/std::max(1.,nd.total);h<<"\n";
     }
     h.close();
     #pragma omp taskloop shared(t)
     for(int i=32;i<50;i++)test(t,i);
    }
    #pragma omp taskloop shared(empty)
    for(int i=0;i<32;i++)test(empty,i);
  }
 }
}
