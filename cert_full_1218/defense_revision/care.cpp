#include "measure.hpp"
#include "project.hpp"
#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <omp.h>
using namespace cbtc;
namespace {
struct Load {
    double freq[3][5]{};
    int first[3]{-1,-1,-1};
    explicit Load(int seed){
        std::ifstream f("results/confirm/FSP_Project_"+std::to_string(seed)+".csv");
        std::string s;std::getline(f,s);
        for(int k=0;k<9;k++){
            std::getline(f,s);std::replace(s.begin(),s.end(),',',' ');
            std::istringstream z(s);int i,j,a;z>>i>>j;
            if(!z||i!=k/3||j!=k%3)throw std::logic_error("missing action row");
            for(double &v:freq[i]){double x;z>>x;v+=x;}
            z>>a;
            if(!z||(first[i]!=-1&&a!=first[i]))throw std::logic_error("inconsistent projection");
            first[i]=a;
        }
        for(int i=0;i<3;i++){
            double w=0;for(double v:freq[i])w+=v;
            if(w==0)throw std::logic_error("empty votes");
            for(double& v:freq[i])v/=w;
        }
    }
};
struct Care {
    const Load& scores;
    FastRNG& rng;
    int variant=0;
    int old=0;
    int operator()(int n,const DefObs& o){
        if(o.mask==1)return 0;
        const int now=o.flag[0];
        if(n==1){
            old=now;
            int voted=scores.first[now];
            if(variant==0)return voted;
            if(variant==1&&now!=2)return 0;
            if(variant==2&&now==1)return rng.uniform01()<scores.freq[now][1]?1:0;
            if(variant==3&&now==1)return 0;
            return voted;
        }
        if(!o.phase[0] && now==2 && (o.mask&2)){
            if(variant && old==2)return 0;
            return 1;
        }
        if(!o.phase[1] && o.flag[1]==2 && (o.mask&8)){
            if(variant && (old!=0||now!=0))return 0;
            return 3;
        }
        return 0;
    }
};
}
int main(){
    Config c;c.T=4;c.att_end_time=45;c.att_budget2=8;
    EvalConfig ec;ec.N_eval_lo=30000;ec.N_orlc_hi=600000;ec.N_ref_J0=150000;ec.bonferroni_M=800;
    const char* label[]={"FSP_Project","FSP_Care","FSP_Mixed","FSP_Reserve"};
    std::ofstream f("results/care/raw.csv"),g("results/care/common.csv");
    f<<"seed,method,W_lo,W_est,W_hi,brake,stop,false_sw,cool_hit,unfinished,idle_loss,idle_false_sw,nominal_loss,script_mean_loss,learned_short_freq\n"<<std::setprecision(16);
    g<<"seed,method,scenario,N,loss,loss_se,brake,stop,false_sw,cool_hit,accepted,unfinished,actions,short,long,fallback,d2,d3,p95_2,p95_3\n"<<std::setprecision(16);
    #pragma omp parallel for num_threads(12) schedule(dynamic,1)
    for(int seed=4100;seed<4120;seed++){
        const auto ref=estimate_baseline_ref(c,seed,ec);
        const Load data(seed);
        for(int variant=0;variant<4;variant++) {
            const auto v=evaluate_defender(c,seed,ec,ref,[&](FastRNG& r,int*,int*){
                return Care{data,r,variant};
            });
            #pragma omp critical
            {
             f<<seed<<","<<label[variant]<<","<<v.W_lo<<","<<v.W_est<<","<<v.W_hi<<","<<v.brake<<","<<v.stop<<","<<v.false_sw<<","<<v.cool_hit<<","<<v.unfinished<<","<<v.idle_loss<<","<<v.idle_false_sw<<","<<v.nominal_loss<<","<<v.script_mean_loss<<","<<data.freq[1][1]<<std::endl;
             for(int j=0;j<7;j++) {
                auto& u=v.panel[j];
                g<<seed<<","<<label[variant]<<","<<j<<","<<ec.N_eval_lo<<","<<u.loss_mean<<","<<u.loss_se<<","<<u.brake<<","<<u.stop<<","<<u.false_sw<<","<<u.cool_hit<<","<<u.accepted<<","<<u.unfinished<<","<<u.def_actions<<","<<u.def_S<<","<<u.def_L<<","<<u.fallback_rate<<","<<u.d2<<","<<u.d3<<","<<u.p95_2<<","<<u.p95_3<<"\n";
             }
            }
        }
        #pragma omp critical
        std::cout<<"done "<<seed<<std::endl;
    }
    return (f&&g)?0:1;
}
