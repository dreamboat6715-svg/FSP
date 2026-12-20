"""Post-freeze diagnostics. The evaluation panels are never used for fitting or selection.
No action probabilities from the diagnostic LP are written or deployed.
"""
from fixture import *
import inspect
def support():
    import fixture
    assert not Path('audit_totals.csv').exists()
    spec=json.loads(Path('data/protocol.json').read_text())
    assert spec['primary']=='FSP_One' and spec['test_seeds']==[7150,7169]
    for n,v in spec['hashes'].items():assert sha(here.parent/n)==v
    src=inspect.getsource(fixture.development)
    src=once(src,"    with tempfile.TemporaryDirectory", """    body=body.replace('6370','7150').replace('num_threads(10)','num_threads(2)')
    body=once(body,'Acc>,14>', 'Acc>,140>')
    body=once(body,'ix<14;', 'ix<140;')
    body=once(body,'i<14;', 'i<140;')
    body=once(body,'development.csv','audit_totals.csv')
    with tempfile.TemporaryDirectory""")
    env=vars(fixture).copy()
    exec(compile(src,'<fixed-held-out-accounting>','exec'),env)
    env['development']()
    Path('audit_totals.sha256').write_text(sha(Path('audit_totals.csv'))+'  audit_totals.csv\n')
if __name__=='__main__':support()
