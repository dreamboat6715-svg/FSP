"""Rebuild derived outputs after checking, with no additional simulation unless requested."""
from pathlib import Path
import argparse, subprocess, sys, os, json, hashlib, tempfile, time
here=Path(__file__).resolve().parent
os.chdir(here)
def run(*args):
    print(' '.join(str(x) for x in args),flush=True)
    subprocess.run(args,check=True)
def py(*args):run(sys.executable,'-B','-X','utf8',*args)
def native(stem,tmp):
    d=Path(tmp).relative_to(here) if Path(tmp).is_absolute() else Path(tmp)
    obj=d/(stem+'.o');exe=d/(stem+'.exe')
    run('g++','-pipe','-I../src','-O3','-march=native','-ffp-contract=off','-std=c++17','-fopenmp','-c',stem+'.cpp','-o',obj)
    run('g++','-pipe','-fopenmp',obj,'-o',exe)
    run(exe)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--rerun',action='store_true',help='run any missing E3 sets at full size')
    a.add_argument('--tests',action='store_true',help='compile and test deployment code')
    a.add_argument('--wait',action='store_true',help='wait for replication only')
    args=a.parse_args()
    for k in ['src/sim.hpp','src/run_tierB.cpp','results/tierB_results.csv','results/tierA/frozen_game.txt']:
        if not (here.parent/k).is_file():raise FileNotFoundError('Keep this extension beside the user-provided src/ and results/: '+k)
    if args.wait:
        start=time.monotonic()
        while not Path('results/replication/ok.json').is_file():
            if time.monotonic()-start>1800:raise TimeoutError('No completion marker')
            time.sleep(4)
    if args.tests or args.rerun:
        with tempfile.TemporaryDirectory(dir='.',prefix='build_test_') as d:
            native('test_project',d);native('test_balance',d)
    if args.rerun:
        for group,cmd in [
                ('confirm',['run.py']),
                ('replay',['run.py','--threads','2','--name','replay','--seeds','1','--start','1000','--family','400']),
                ('care',['care.py']),('replication',['final_run.py'])]:
            if not (Path('results')/group/'ok.json').is_file():
                if (Path('results')/group/'plan.json').exists():raise FileExistsError(group+' is unfinished. Check its log before retrying in a clean copy.')
                py(*cmd)
        if not Path('frontier_raw.csv').is_file():
            with tempfile.TemporaryDirectory(dir='.',prefix='build_lp_') as d:native('frontier',d)
        if not Path('numeric/output/verified.json').is_file():
            for cmd in ['numeric_fsp','rational','sampled','run_latin']:py('numeric/'+cmd+'.py')
    if not Path('tables/support.csv').exists():
        py('compare.py')
    for cmd in ['calibration','compare','validation','frontier','charts','final_charts','numeric/verify','brief']:
        py(cmd+'.py')
    for f in ('tables/audit.json','final/verified.json'):
        report=json.loads(Path(f).read_text(encoding='utf8'))
        for n,h in report['files'].items():
            assert hashlib.sha256((Path(f).parent/n).read_bytes()).hexdigest()==h
    assert json.loads(Path('numeric/output/verified.json').read_text())['strict_passed']
    print("All checks passed.")
if __name__=='__main__':main()
