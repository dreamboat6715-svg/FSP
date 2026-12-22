"""Create a clean immutable artifact after completing the formal audit."""
import zipfile,hashlib
from pathlib import Path
HOME=Path(__file__).resolve().parents[1]
def main(out=None):
    if out is None:
        out=HOME.parent/'FSP-fair20-完整复现.zip'
    files=[HOME/p for p in ('README.md','reproduce_fair.py','requirements20.txt','pyproject.toml',
           '.gitignore','.gitattributes','results/run20/calibration.json')]
    for part in ('cbtc_fsp','scripts','tests'):
        files.extend((HOME/part).glob('*.py'))
    files.extend((HOME/'docs').glob('*.md'))
    data=HOME/'results/fair'
    assert (data/'audit.json').is_file() and (data/'summary/实验复核.md').is_file()
    files.extend(f for f in data.rglob('*') if f.is_file() and f.suffix in
                 ('.json','.npz','.csv','.pdf','.png','.md'))
    sources=sorted([(f,'FSP-fair20/'+f.relative_to(HOME).as_posix()) for f in files])
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f,name in sources:
            z.write(f,name,compress_type=zipfile.ZIP_STORED if f.suffix in
                    ('.npz','.pdf','.png') else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(out) as z:
        assert len(z.namelist())==len(set(z.namelist()))==len(sources)
        for f,name in sources:
            assert '..' not in Path(name).parts and not Path(name).is_absolute()
            assert z.read(name)==f.read_bytes(),name
    with out.open('rb') as r:
        sha=hashlib.file_digest(r,'sha256').hexdigest()
    out.with_suffix('.zip.sha256').write_text(sha+'  '+out.name+'\n',encoding='utf8')
    print(len(files),out.stat().st_size,sha)
if __name__=='__main__': main()
