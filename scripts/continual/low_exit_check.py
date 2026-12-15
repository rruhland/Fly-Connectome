"""Exploratory analysis of low departures. No player or selection code."""
from collections import Counter
from pathlib import Path
import numpy as np
from . import low_edge_score as study,exit_signal as signal
from .low_edge import ROOT,_read,_write,digest


def run():
    src = ROOT/'results.json'
    assert study.report()==_read(src)
    kinds = Counter()
    velocity = []
    for j in range(4):
        with np.load(ROOT/f'trial-{j}.npz') as f:
            x = f['exit']
            for v in x[(x[:,:,1]==1)&(x[:,:,3]>0)]:
                kinds[signal.kind(signal.project(v[[5,6,7,2,3,4]]))] += 1
                velocity.append(v[3])
    assert len(velocity)==sum(r['forward'] for r in _read(src)['rows'])
    files = [Path(__file__),Path(signal.__file__),src]
    _write(ROOT/'projected.json',dict(kinds=dict(kinds),median=float(np.median(velocity)),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
