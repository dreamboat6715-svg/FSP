"""From a fresh directory: python reproduce_fair.py --fresh ../FSP-repeat --workers 8"""
import os,sys,shutil,subprocess,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def fresh(dst):
    dst=dst.resolve()
    if dst==ROOT or ROOT in dst.parents or dst.exists():
        raise FileExistsError('Choose a new directory outside the reference run.')
    dst.mkdir(parents=True)
    for group in ('scripts','cbtc_fsp','tests'):
        (dst/group).mkdir()
        for f in (ROOT/group).glob('*.py'): shutil.copyfile(f,dst/group/f.name)
    for name in ('requirements20.txt','pyproject.toml','reproduce_fair.py','README.md','.gitattributes'):
        shutil.copyfile(ROOT/name,dst/name)
    return dst

def main():
    args=argparse.ArgumentParser()
    args.add_argument('--workers',type=int,default=8)
    mode=args.add_mutually_exclusive_group(required=True)
    mode.add_argument('--fresh',type=Path,metavar='NEW_DIRECTORY')
    mode.add_argument('--resume',action='store_true')
    mode.add_argument('--verify',action='store_true')
    mode.add_argument('--tests',action='store_true')
    mode.add_argument('--tables',action='store_true')
    p=args.parse_args()
    env=os.environ.copy()
    if p.workers<1: raise ValueError('positive worker count required')
    for k in ('NUMBA_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        env[k]='1'
    cwd=fresh(p.fresh) if p.fresh else ROOT
    env['PYTHONUTF8']='1'
    def run(*cmd):
        print('Running',*cmd,flush=True)
        subprocess.run([sys.executable,'-B','-u','-X','utf8',*cmd],check=True,env=env,cwd=cwd)
    def batch(filename,*args):
        run('scripts/'+filename+'.py',*args,'--workers',str(p.workers))
    if p.tests:
        run('-m','pytest','-p','no:cacheprovider','-q','tests','--tb=short')
        return
    if p.fresh or p.resume:
        if not (cwd/'results/run20/calibration.json').exists(): run('scripts/calibrate20.py')
        batch('train_fair','basic','game','neural','mix','rules','E4')
        batch('tune_fair')
        batch('refine_fair')
        batch('supplement20')
        batch('score_run_fair','E4','E2')
        run('scripts/zero_fair.py')
    if not p.tables: run('scripts/audit_fair.py')
    run('scripts/summarize_fair.py')
    run('scripts/report_fair.py')
    run('scripts/difference_fair.py')
    print('Results',cwd/'results/fair/summary')
if __name__=='__main__':
    main()
