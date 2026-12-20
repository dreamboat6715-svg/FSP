"""Package this extension and all summary data next to the existing user suite."""
from pathlib import Path
import hashlib,json,zipfile,os
here=Path(__file__).resolve().parent;os.chdir(here)
def sha(blob):return hashlib.sha256(blob).hexdigest()
assert json.loads(Path('tables/audit.json').read_text())['confirmed']
assert json.loads(Path('final/verified.json').read_text())['complete']
assert json.loads(Path('numeric/output/verified.json').read_text())['strict_passed']
target=here/'FSP_优化与复验.zip'
manifest=here/'SHA256SUMS.txt'
files={}
for p in sorted(here.rglob('*')):
    q=p.relative_to(here)
    if not p.is_file() or 'build_' in q.parts[0] or '__pycache__' in q.parts or p==manifest:continue
    if p.suffix not in ('.py','.hpp','.cpp','.md','.csv','.log','.png','.pdf','.npz','.json','.html'):continue
    files[p.relative_to(here.parent).as_posix()]=p
assert all('defense_revision/'+q in files for q in ['README.md','REPRODUCE.md','figures/comparison.png','figures/replication.png','final/verified.json','final/main.csv','final/paired.csv','final/overview.csv','results/replication/raw.csv','results/replication/common.csv','tables/paired.csv','tables/main.csv','tables/care.csv','results/confirm/raw.csv','results/care/common.csv','numeric/output/verified.json'])
hashes={n:sha(f.read_bytes()) for n,f in files.items()}
manifest.write_text(''.join(v+'  '+k+'\n' for k,v in hashes.items()),encoding='utf8')
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for k,f in files.items():z.write(f,k)
    z.write(manifest,'defense_revision/SHA256SUMS.txt')
with zipfile.ZipFile(target) as z:
    assert len(z.namelist())==len(files)+1 and not z.testzip()
    assert all(sha(z.read(k))==v for k,v in hashes.items())
    assert z.read('defense_revision/SHA256SUMS.txt')==manifest.read_bytes()
target.with_suffix('.zip.sha256').write_text(sha(target.read_bytes())+'  '+target.name+'\n',encoding='utf8')
print(len(files)+1,target.stat().st_size)
