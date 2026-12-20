"""Bundle this revision and check each compressed member against the workspace."""
from verify import base,digest,verify
import hashlib,zipfile,json
def write():
    assert (base/'README.md').exists() and (base/'REPRODUCE.md').exists()
    verify()
    dst=base/'robust_revision.zip'
    files={}
    for f in sorted(base.rglob('*')):
        rel=f.relative_to(base)
        if not f.is_file() or f.is_symlink():continue
        if len(rel.parts)>1 and rel.parts[0] not in {'archive','tier_a','results','figures','tables'}:continue
        if any(part.startswith(('.','__','build_')) for part in rel.parts):continue
        if f.suffix.lower() not in {'.py','.hpp','.cpp','.md','.csv','.png','.pdf','.json','.log'}:continue
        files[rel.as_posix()]=digest(f)
    manifest=base/'SHA256SUMS.txt'
    manifest.write_text(''.join(f'{v}  {k}\n' for k,v in files.items()),encoding='utf8')
    files[manifest.name]=digest(manifest)
    with zipfile.ZipFile(dst,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for f in files:z.write(base/f,'robust_revision/'+f)
    with zipfile.ZipFile(dst) as z:
        assert z.testzip() is None
        assert sorted(z.namelist())==sorted('robust_revision/'+p for p in files)
        for f,v in files.items():
            assert hashlib.sha256(z.read('robust_revision/'+f)).hexdigest()==v
    print('Members',len(files),'bytes',dst.stat().st_size,'SHA256',digest(dst))
if __name__=='__main__':write()
