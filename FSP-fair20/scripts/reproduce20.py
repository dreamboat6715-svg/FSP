"""Reproduce E2/E4 or verify a completed archive. Never deletes existing results."""
import argparse,os,sys,subprocess
from pathlib import Path
HOME=Path(__file__).resolve().parents[1]
DATA=HOME/'results'/'run20'
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['PYTHONUTF8']='1'
def run(script,*args):
    print('Running',script,*args,flush=True)
    subprocess.run([sys.executable,'-B','-X','utf8','-u',str(HOME/'scripts'/script),*args],cwd=HOME,check=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true',help='Fit, validate, evaluate, then audit. Reuse verified checkpoints.')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if not __debug__ or args.workers<1:
        parser.error('Enable assertions and use at least one worker.')
    jobs=['--workers',str(args.workers)]
    if args.run:
        if not (DATA/'calibration.json').exists():
            run('calibrate20.py')
        run('train_baselines20.py',*jobs)
        run('train_fsp20.py','--stage','first',*jobs)
        for src,target in [('tune20','shortlist'),('refine20','chosen'),('challenger20','challenge_choice'),('gates20','locked')]:
            if not (DATA/'dev'/(target+'.json')).exists():
                run(src+'.py')
        run('finish20.py',*jobs)
        run('supplement20.py',*jobs)
        run('confirm20.py',*jobs)
        run('zero_fpr20.py')
    if not (DATA/'final/manifest.json').exists():
        parser.error('No existing results. Run with --run from a clean copy to train.')
    run('finish20.py','--audit-only')
    run('confirm20.py','--merge-only')
    run('audit20.py')
    run('summarize20.py','--root','results/run20/final')
    run('report20.py')
    print('Verified results in', DATA/'final/summary')
if __name__=='__main__':
    main()
