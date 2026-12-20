"""Zip the extension and verify every entry. Does not archive the user's parent suite."""
from fixture import here,sha
from pathlib import Path
import json,hashlib,zipfile
def build_package():
    review=json.loads(Path("summary/checks.json").read_text())
    assert review['passed'] and review['test_deployments']==380
    assert json.loads(Path('evidence/verified.json').read_text())['B0_match_verified']
    for k,h in review['tables'].items():assert sha(Path("summary")/k)==h
    for k,h in json.loads(Path("data/protocol.json").read_text())['hashes'].items():assert sha(here.parent/k)==h
    for k,h in json.loads(Path("data/ok.json").read_text()).items():assert sha(Path('data')/k)==h
    target=here/'FSP_One_三指标复验.zip'
    manifest=here/'SHA256SUMS.txt'
    files={}
    for x in sorted(here.rglob('*')):
        n=x.relative_to(here)
        if not x.is_file() or (len(n.parts)>1 and n.parts[0] not in ['data','summary','figures','evidence']):continue
        if x.suffix not in ('.md','.py','.cpp','.hpp','.json','.csv','.log','.png','.pdf') and x.name!='audit_totals.sha256':continue
        files[x.relative_to(here.parent).as_posix()]=x
    for n in ('README.md','REPRODUCE.md','one.hpp','prior.csv','spec.json','fixture.py','audit_totals.csv',
              'data/common.csv','summary/overview.csv','evidence/verified.json','figures/comparison.pdf','figures/envelope.png'):
        assert 'single_fsp/'+n in files
    digests={k:sha(v) for k,v in files.items()}
    manifest.write_text(''.join(v+'  '+k+'\n' for k,v in digests.items()),encoding='utf8')
    files['single_fsp/'+manifest.name]=manifest
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for k,x in files.items():z.write(x,k)
    with zipfile.ZipFile(target) as z:
        assert len(z.namelist())==len(files) and not z.testzip()
        assert all(hashlib.sha256(z.read(k)).hexdigest()==sha(v) for k,v in files.items())
    target.with_suffix('.zip.sha256').write_text(sha(target)+'  '+target.name+'\n',encoding='utf8')
    print('Archive passed',len(files),'entries, bytes',target.stat().st_size)
if __name__=='__main__':build_package()
