"""Build a standalone ZIP from the finished experiment. No caches or unrelated files."""
import hashlib,zipfile
from pathlib import Path
HOME=Path(__file__).resolve().parents[1]
def package():
    out=HOME.parent/'FSP-20-完整复现.zip'
    if out.exists():
        raise FileExistsError('Keep the existing archive and package from a new directory.')
    include=[HOME/p for p in ['README.md','REPRODUCE.md','requirements20.txt','requirements.txt','pyproject.toml',
                              '.gitattributes','.gitignore','docs/fsp_comparison_experiment_design.md']]
    for path,pattern in [('scripts','*20.py'),('tests','*.py'),('cbtc_fsp','*.py')]:
        include.extend((HOME/path).glob(pattern))
    results=HOME/'results/run20'
    assert (results/'final/summary/实验复核.md').exists()
    include.extend(p for p in results.rglob('*') if p.suffix in ('.npz','.json','.csv','.pdf','.png','.md') and p.is_file())
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as target:
        for p in sorted(include):
            target.write(p,'FSP-20/'+p.relative_to(HOME).as_posix(),
                    compress_type=zipfile.ZIP_STORED if p.suffix in ('.npz','.pdf','.png') else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None and len(z.namelist())==len(include)==len(set(z.namelist()))
        assert all(not Path(x).is_absolute() and '..' not in Path(x).parts for x in z.namelist())
    with out.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    out.with_suffix('.zip.sha256').write_text(digest+'  '+out.name+'\n',encoding='utf-8')
    print(len(include),out.stat().st_size,digest)
if __name__=='__main__':
    package()
