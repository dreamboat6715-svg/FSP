"""Declared experiment scope. Only preregistered development seeds enter selection."""
from .storage20 import ROOT,read,put,save_model,load_model,hashfile
from pathlib import Path
import hashlib
HOME=ROOT.parents[1]
OUT=HOME/'results'/'fair'
MAIN=('FSP','Posterior','OneStep','Mixed_Q','Minimax','FSP_FQI','OS_MCCFR','Adaptive_FTRL')
EXTRA=('Nominal_Q','Visit_FSP','NFSP','PPO')
EXT=('Passive','Random','AFS','IUI','IUI_Rand','PLG_old','EqualMix')
ABL={'Full':{},'Global':{'ablation_A1_global':True},'Default':{'ablation_A2_default_dsw':True},
     'Reuse':{'ablation_A3_biased_avg':True},'LastEval':{},'LastUpdate':{'ablation_A4_output_last':True},
     'NoCap':{'ablation_A4b_no_round_cap':True},'Wide':{'reward_range':(0.,1.)},
     'NoZero':{'zero_det_radius':False},'Original':{'reward_range':(0.,1.),'zero_det_radius':False}}
BUDGET={'E2':(1400000,1400000,10000),'E4':(900000,600000,8000),'dev':(1400000,0,0)}
BASIC=('FSP','Mixed_Q','Nominal_Q','OS_MCCFR','Visit_FSP')
DEVS=('FSP','Mixed_Q','FSP_FQI','OS_MCCFR','Adaptive_FTRL','NFSP','PPO')
def seed_for(g,i):
    return dict(E2=10000000,E4=230000000,dev=450000000)[g]+10000000*i
def fitted(g,s,m):
    return OUT/'fits'/g/f'{s:02d}'/f'{m}.npz'
def digest(files):
    return hashlib.sha256(''.join(hashfile(HOME/x) for x in files).encode()).hexdigest()
def train_sources(m):
    files=['config','observations','storage20','fast_sim','fast_orlc','fast_solvers','fair_common','fair_spec']
    if m in ('Posterior','OneStep'): files+=['rulefair']
    if m in ('FSP_FQI','Adaptive_FTRL'): files+=['gamefair']
    if m in ('NFSP','PPO'): files+=['neuralfair']
    if m in ('Minimax','EqualMix'): files+=['mixfair']
    return ['cbtc_fsp/'+f+'.py' for f in files]+['scripts/train_fair.py']
