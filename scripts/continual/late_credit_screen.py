"""CL1689. Reissue full motor histories on fixed camera evidence."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import late_credit as study
from .late_credit import ROOT,fit,screen,comparison,run,ref,motor,src,film,KINDS

MODES = ('base',*KINDS,*(k+'-'+m for k in KINDS for m in ('fixed','reset','snapshot','wrong')))


def commands(play,e,bank,w):
    x = fit.baseline(e)
    a,b = fit.rates(x,study.basis(e),w)
    batch = np.stack([x,a,b,*([a]*4),*([b]*4)])
    p = e['p'][0]
    states = bank.copy()
    for i in (3,7):
        states[i:i+2] = run.start(2)
        if e['r']['offer']>0:
            screen.swap(states[i+3])
    bank[:] = states
    u,q = play(p,e,batch,bank)
    for i in (3,7):
        for j,k in ((i,'fixed'),(i+2,'snapshot')):
            m = states[j:j+1].copy()
            u[j:j+1],q[j:j+1] = play(p,e,batch[j:j+1],m,learning=k)
            bank[j:j+1] = m
        if not e['r']['offer']:
            slot = 1 if i==3 else 2
            np.testing.assert_array_equal(u[slot],u[i+1])
            np.testing.assert_array_equal(u[slot],u[i+3])
    np.testing.assert_array_equal(u[0],e['tape'])
    motor.check_commands(e,u)
    return u,q


def main():
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(study.__file__),Path(fit.__file__),
             Path(screen.__file__),Path(comparison.__file__),*run.sources()]
    values = []
    for k in KINDS:
        f = ROOT/f'{k}.json'
        files.append(f)
        d = json.loads(f.read_bytes())
        assert src.pins(list(map(Path,d['pins'])))==d['pins']
        values.append(d['weights'])
    data,stats = {},{}
    with (fit.runtime() as (play,sim),patch.multiple(comparison,commands=commands,MODES=MODES)):
        for panel in film.PANELS:
            rows = [r for h in film.histories(files,panel)
                    for r in comparison.trial(play,sim,np.array(values),h)]
            data[panel] = rows
            stats[panel] = comparison.summarize(rows)
            for k,d in stats[panel].items():
                print(panel,k,d['hits'],d['reached'][:3],d['floor'],d['high'],d['turns'],d['missed'])
    out = dict(rows=data,stats=stats,pins=src.pins(files),modes=MODES,cpu=ref.job.cpu())
    with (ROOT/'screen.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(out,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
