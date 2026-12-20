"""Cross-build replay, no changes to either solver."""
from fixture import *
def tests():
    out=[]
    for flag in (False,True):
        with tempfile.TemporaryDirectory(dir=here,prefix='build_test_') as t:
            d=Path(t)
            shutil.copyfile("one.hpp",d/"one.hpp")
            body=Path("test.cpp").read_text(encoding='utf8')
            if flag:
                prepare(d)
                sim=(d/'sim.hpp').read_text(encoding='utf8')
                # Separate reference using an uncompressed, time-stamped record per link.
                sim=once(sim,'    EpisodeResult res;', '''    bool marked[MAX_M][121]={};
    bool truth[4][MAX_M]={};
    bool returned_alert[4][MAX_M]={};
    EpisodeResult res;''')
                sim=once(sim,'                x.transmit(t, k, tr[j]);','''                marked[j][t]=int(k)>=1 && int(k)<=4;
                x.transmit(t, k, tr[j]);''')
                sim=once(sim,'            if (!cfg.infinite_tokens) tokens -=','''            for(int l=t;l>=0 && l>t-(m==1?8:40);l--)truth[n][j]|=marked[j][l];
            if (!cfg.infinite_tokens) tokens -=''')
                sim=once(sim,'        x.delivered = job.answer;','''        x.delivered = job.answer;
        returned_alert[job.n][job.j]=(x.delivered==2);''')
                sim=once(sim,'    return res;', '''    for(int i=1;i<=2;i++)for(int j=0;j<2;j++){
        const unsigned mask=1u<<(2*(i-1)+j);
        assert(bool(res.audit.proof&mask)==truth[i][j]);
        assert(bool(res.audit.alerts&mask)==returned_alert[i][j]);
    }
    return res;''')
                (d/'sim.hpp').write_text(sim,encoding='utf8')
                body='#define AUDITED\n'+body
            else:
                for f in source.glob("*.hpp"):shutil.copyfile(f,d/f.name)
            exe=build(d,body,'test')
            report=sp.check_output([str(exe)],text=True)
            print(report,flush=True)
            out.append(report.splitlines())
    assert out[0][0]==out[1][0]
    return dict(paired_episodes=71400,unmodified=out[0][0],instrumented=out[1][0],edge_counts=out[1][1],policy_checks=out[1][2],passed=True)
if __name__=='__main__':
    Path('checks.json').write_text(json.dumps(tests(),indent=2),encoding='utf8')
