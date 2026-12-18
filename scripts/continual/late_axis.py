"""CL468. Measure late direct-joint authority from matched physical starts."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import revisable as replay,local_effects as native
from .revisable import base,digest,_read,_write

ROOT = Path('artifacts/cl468_late_axis')
PROBES = [(when,j,s) for when in ('early','late') for j in range(5) for s in (-1,1)]


def perturb(u,clock,stride):
    out = [u]
    ends = round(clock)
    assert 14<=ends<=len(u)
    for when,j,s in PROBES:
        v = u.copy()
        start,n,angle = (ends-14,6,.09) if when=='early' else (ends-5,4,.045)
        v[start:start+n,j] += s*angle/(n*stride[j])
        out.append(np.clip(v,-.8,.8))
    return np.stack(out)


def training(files):
    ids,keys,values = base.fit.load(files)
    files.update((Path(base.fit.__file__),Path(base.motor.__file__),Path(replay.__file__),Path(native.__file__)))
    return keys[::16],values[::16]


def run(slot,folder=ROOT,generate=None):
    files = {Path(__file__)}
    train = training(files)
    def requests(player,arm,shift,h,r):
        return next(rows),r
    def commands(player,h,args):
        (_,p,t,_,r,_),request = args
        assert r==request
        u = replay.command(train,p,t,r)
        if generate is not None:
            return generate(u,player,p,t,r)
        return perturb(u,r['clock'],player.limits[0,:5])
    def save(path,data):
        assert next(rows,None) is None
        for f in files:
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,data)
    rows = iter(replay.cases(slot,files))
    with patch.multiple(native,ROOT=folder,source=replay,requests=requests,commands=commands,_write=save):
        native.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
