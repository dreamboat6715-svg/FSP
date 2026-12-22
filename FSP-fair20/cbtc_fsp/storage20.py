"""Atomic checkpoints. Policies are plain numeric NPZ, with no executable payloads."""
from pathlib import Path
import hashlib, json, os, time
import numpy as np
from .observations import TabularPolicy

ROOT = Path(__file__).resolve().parents[1]/'results'/'run20'
E2_BASE = ['B4a_NomRL','B4b_DR_RL','B5_VanFSP','B6_OSMCCFR']
RULES = ['B0_Passive','B1_AFS','B2_PLG','B3_IUI','B3_Rand']
AB = {'Full_Alg1':{},'A1_GlobalBound':{'ablation_A1_global':True},
      'A2_DefaultSupport':{'ablation_A2_default_dsw':True},
      'A3_BiasedAveraging':{'ablation_A3_biased_avg':True},
      'A4a_LastRound':{'ablation_A4_output_last':True},
      'A4b_NoRoundCap':{'ablation_A4b_no_round_cap':True},
      'OrigRange_0_1':{'reward_range':(0.,1.),'zero_det_radius':False}}
METHODS = {'E2':['Certified_FSP']+RULES+E2_BASE,'E4':list(AB)}
BUDGET = {'E2':(1400000,1400000,10000),'E4':(900000,600000,8000)}

def put(path,d):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(d,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf8')
    temp.replace(path)

def get(path):
    return Path(path).read_text(encoding='utf-8-sig')

def read(path):
    return json.loads(get(path))

def hashfile(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def group_seed(group,s):
    return 100+s*97 if group=='E2' else 400+s*83

def model_path(group,s,m):
    return ROOT/'models'/group/f'{s:02d}'/f'{m}.npz'

def save_model(path,d,a,meta):
    path.parent.mkdir(exist_ok=True,parents=True)
    arrays={}
    for role,pol in [('D',d),('A',a)]:
        if pol is None:
            continue
        keys=list(pol.table)
        h=np.full((len(keys),9),-1,dtype=np.int32)
        for i,k in enumerate(keys):
            h[i,:len(k)]=k
        arrays['h'+role]=h
        arrays['p'+role]=np.array([pol.table[k] for k in keys],dtype=np.float64).reshape(len(keys),pol.n_actions)
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream,**arrays)
    tmp.replace(path)
    put(path.with_suffix('.json'),dict(meta,sha256=hashfile(path)))

def load_model(path,role='D'):
    meta=read(path.with_suffix('.json'))
    if hashfile(path)!=meta['sha256']:
        raise RuntimeError('checkpoint digest mismatch '+str(path))
    with np.load(path,allow_pickle=False) as f:
        if 'h'+role not in f:
            return None
        h,p=f['h'+role],f['p'+role]
    # Canonical E4 without a round cap can return the initial, uniform policy.
    # Read previously saved zero-row files that predate the shape-preserving writer.
    if p.shape==(0,) and len(h)==0:
        p=p.reshape(0,5 if role=='D' else 9)
    if p.ndim!=2 or len(h)!=len(p):
        raise ValueError('invalid policy matrix')
    pol=TabularPolicy(p.shape[1])
    for k,v in zip(h.tolist(),p):
        if -1 in k:
            k=k[:k.index(-1)]
        pol.table[tuple(k)]=v
    return pol
