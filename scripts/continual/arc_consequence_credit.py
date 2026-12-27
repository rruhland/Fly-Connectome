"""CL1663 supplement. Cross the current optical readout and earlier body memory."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import arc_consequence as study
from .arc_consequence import ROOT, MODES, run, ref, src, motor, law, fork

NAMES = ('reset','vision','history','carry')


def group(play,sim,batch,w):
    states = run.start(4)
    rows = []
    for e in batch:
        states[1] = states[0]
        states[2] = states[3]
        x = study.adjust(e,w,['reset','carry','reset','carry'])
        p = e['p'][0]
        u,q = play(p,e,x,states)
        motor.check_commands(e,u)
        y = sim(p,u,e['setup'])
        n = run.fit.prev.count(y,e['deadline'])
        r = e['r']
        lo = r['start']
        raw = np.abs(x[0,:,2::11]-x[1,:,2::11])
        cue = np.flatnonzero(raw.max(1)>1.e-10)
        changes = []
        for a,b in [(0,1),(2,3),(0,2),(0,3)]:
            diff = np.abs(u[a]-u[b]).max(1)
            changed = np.flatnonzero(diff)
            t = int(changed[0]) if len(changed) else None
            if t is not None and (a,b) in ((0,1),(2,3)):
                assert len(cue) and t>=lo+cue[0]
                np.testing.assert_array_equal(q[a,:t+1],q[b,:t+1])
            changes.append(dict(index=t,peak=int(diff.max()),delta=int(n[b]-n[a])))
        if r['offer']==0:
            assert all(v['index'] is None for v in changes)
        rows.append(dict(seed=r['seed'],panel=e['panel'],scores=n.tolist(),changes=changes,
                         cue=None if not len(cue) else int(lo+cue[0]),raw=float(raw.max(initial=0.))))
    return rows


def main():
    files,prior = study.setup()
    old = ROOT/'results.json.gz'
    previous = json.loads(gzip.decompress(old.read_bytes()))['rows']
    files.extend([Path(__file__),old,ROOT/'fit.json',ROOT/'ATTRIBUTION.md'])
    w = np.tile(json.loads((ROOT/'fit.json').read_bytes())['w'],(4,1))
    with run.runtime() as play,law.runtime(fork) as sim:
        rows = [r for part in ('screen','switch') for b in study.histories(files,prior,part)
                for r in group(play,sim,b,w)]
    for r,b in zip(rows,previous,strict=True):
        assert (r['seed'],r['panel'])==(b['seed'],b['panel'])
        assert r['scores'][::3]==[b['hits'][MODES.index(k)] for k in ('reset','carry')]
    for k in range(4):
        v = [r['changes'][k] for r in rows]
        print(k,sum(x['index'] is not None for x in v),[x['delta'] for x in v if x['delta']])
    with (ROOT/'credit.json').open('x') as f:
        json.dump(dict(rows=rows,names=NAMES,pins=src.pins(files),cpu=ref.job.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
