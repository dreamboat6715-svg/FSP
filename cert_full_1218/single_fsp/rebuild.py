"""Recompute summaries against raw data or, in a new copy, repeat the complete experiment."""
from fixture import *
import argparse, re
def step(f):
    print('Running',f,flush=True)
    sp.run([sys.executable,'-B','-X','utf8',f+'.py'],check=True)
def exact():
    from confirm import generate
    d=json.loads(Path("data/protocol.json").read_text())
    s,ev=generate()
    with tempfile.TemporaryDirectory(dir=here,prefix="build_audit_") as tk:
        tmp=Path(tk)
        prepare(tmp)
        (tmp/'driver.cpp').write_text(s,encoding='utf8')
        (tmp/'measure.hpp').write_text(ev,encoding='utf8')
        for n,h in d['compiled'].items():assert sha(tmp/n)==h,n
    assert sha(Path("audit_totals.csv"))==Path("audit_totals.sha256").read_text().split()[0]
    print("Compiled inputs matched.")
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--fresh',action='store_true',help='repeat all experiments in a code-only copy')
    ap.add_argument('--tests',action='store_true',help='recompile the pristine and instrumented fixtures for a replay')
    args=ap.parse_args()
    assert __debug__,'Do not use python -O'
    if args.fresh:
        if any(Path(n).exists() for n in ['data','development.csv','prior.csv','audit_totals.csv']):
            raise FileExistsError("Use a new code-only single_fsp directory and keep the original outputs.")
        for s in ['fixture','freeze','unit','confirm','bounds']:step(s)
    elif args.tests:step('unit')
    exact()
    for s in ['frontier','analysis','feasible','plots','report']:step(s)
    c=json.loads(Path('summary/checks.json').read_text())
    assert c['passed'] and c['replay_checks']['passed']
    for n,h in c['tables'].items():assert sha(Path("summary")/n)==h
    for n in ['README.md','REPRODUCE.md']:
        for v in re.findall(r'\]\(([^)]+)\)',Path(n).read_text(encoding='utf8')):
            if '://' not in v:assert Path(v).is_file(),v
    print("Rebuild complete. All checks passed.")
if __name__=='__main__':main()
