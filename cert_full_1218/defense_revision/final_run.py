"""Fresh replication. Freeze all defense operating points before reading its test outcomes."""
import run
from run import Path,replace,sha,json
from argparse import Namespace
def build_variant():
    s,ev=original()
    s=replace(s,'#include "project.hpp"','#include "balance.hpp"')
    s=s.replace('n_seeds * 14','n_seeds * 17').replace('job / 14','job / 17').replace('job % 14','job % 17')
    s=s.replace('defense::Adapter policy','defense::FinalAdapter policy').replace('defense::label(variant)','defense::final_name(variant)').replace('variant!=defense::Prior','variant!=defense::FixedRate && variant!=defense::Rule7')
    assert s.count('defense::FinalAdapter policy')==1
    return s,ev
original=run.generate
if __name__=='__main__':
    # Specialize the runner's output sizes and locked source hashes without changing the base runner.
    import inspect
    code=inspect.getsource(run.execute)
    code=replace(code,'algorithms=14','algorithms=17')
    code=replace(code,"primary='FSP_Project'","primary='FSP_Balance'")
    code=replace(code,"('raw',14),('common',98)","('raw',17),('common',119)")
    code=replace(code,"here/'project.hpp'","here/'balance.hpp',here/'final_run.py',here/'project.hpp'")
    entry=vars(run).copy()
    entry['generate']=build_variant
    exec(compile(code,'<replication>','exec'),entry)
    entry['execute'](Namespace(name='replication',start=5600,seeds=20,threads=14,family=800))
