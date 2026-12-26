"""CL1431. Validate controls against CL1430 at every movement."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from . import learned_transfer as run, transfer_likelihood_score as old

ROOT = Path('artifacts/cl1431_learned_transfer')
METHODS = old.METHODS+('learn','between','no_evidence')


class Memory(run.Skill):
    @property
    def trace(self):
        return self.memory.trace

    @property
    def mass(self):
        return getattr(self,'importance',np.empty((3,0)))[0]

    @property
    def movement(self):
        return getattr(self,'importance',np.empty((3,0)))[2]

    @property
    def past(self):
        return self.memory.past


def main():
    t = process_time()
    src = old.ROOT/'results.json'
    previous = json.loads(src.read_text())
    files = {Path(__file__),Path(run.__file__),src,ROOT/'PROTOCOL.md',*map(Path,previous['pins'])}
    groups,evidence = old.inputs(files)
    assert evidence==previous['recordings']
    runs,stats = {},{}
    proxy = SimpleNamespace(Archive=Memory,empty=old.law.empty,solve=old.law.solve,COUNT=old.law.COUNT)
    with patch.multiple(old,law=proxy,METHODS=METHODS):
        for k,earlier in previous['runs'].items():
            step = 1 if '60' in k else 2
            data = [old.stream(old.previous.blocks(*g,step,k.endswith('desk'))) for g in groups]
            for a,b in zip(data,earlier,strict=True):
                for name in b:
                    for r,s in zip(a[name],b[name],strict=True):
                        assert r['key']==s['key']
                        for field in ('early','all','found','false'):
                            np.testing.assert_allclose(r[field][:5],s[field],rtol=0,atol=1.e-12)
            stats[k],runs[k] = old.summarize(data),data
            for name in stats[k]:
                stats[k][name]['opening_wins_vs_pool'] = sum(a[name][0]['all'][5]<a[name][0]['all'][2] for a in data)
            print(k,{b:np.round(v['all'],5).tolist() for b,v in stats[k].items() if b.endswith('return')},flush=True)
    main = stats['table60_sim']
    gate = all(v['all'][5]<v['all'][2] for k,v in main.items() if k.endswith('return')) and (
        main['table_return']['all'][5]<main['table_return']['all'][0])
    d = dict(stats=stats,runs=runs,methods=METHODS,cpu=process_time()-t,gate=gate,recordings=evidence,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(gate,d['cpu'])


if __name__=='__main__':
    main()
