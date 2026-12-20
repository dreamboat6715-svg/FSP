"""Paired operating points from saved FSP votes. Do not transfer the original training certificate."""
from run import here,generate,sha,Path,sp,json,tempfile
import time,sys
base=Path('results/confirm')
if '--wait' in sys.argv:
    start=time.monotonic()
    while not (base/'ok.json').exists():
        if time.monotonic()-start>2400:raise RuntimeError('main run has not finished')
        time.sleep(5)
d=Path('results/care');d.mkdir(exist_ok=True)
if (d/'ok.json').exists():raise FileExistsError('existing completed run')
for k,h in json.loads((base/'ok.json').read_text()).items():
    assert sha(base/k)==h
s,measure=generate()
with tempfile.TemporaryDirectory(dir='.',prefix='build_check_') as tmp:
    p=Path(tmp).relative_to(here) if Path(tmp).is_absolute() else Path(tmp)
    (p/'measure.hpp').write_text(measure,encoding='utf8')
    sp.run(['g++','-pipe','-std=c++17','-O3','-march=native','-ffp-contract=off','-fopenmp','-I../src','-I'+str(p),'-c','care.cpp','-o',str(p/'care.o')],check=True)
    sp.run(['g++','-pipe','-fopenmp',str(p/'care.o'),'-o',str(p/'care.exe')],check=True)
    sp.run([str(p/'care.exe')],check=True)
for file,n in [('common',560),('raw',80)]:assert len((d/(file+'.csv')).read_text().splitlines())==n+1
(d/'ok.json').write_text(json.dumps({f.name:sha(f) for f in d.glob('*.csv')},indent=2))
