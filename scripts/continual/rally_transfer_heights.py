"""CL1687. Check the gaps between the three original height tests."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import rally_transfer_native as run
from .rally_transfer_native import ROOT, cpu, digest, pins, drive, cuts

OUT = ROOT/'heights.json'
PLAN = ROOT/'HEIGHTS.md'
LOCK = '76dd5e508d227685d8ee6859e670bde69ff7b781b3dacb38905f91ae134c60cd'
CASES = ((31,(0,2,3)),(34,(0,)),(20,(0,6)),(23,(0,)))


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    assert digest(PLAN) == LOCK
    assert digest(run.OUT) == 'd5041461c350c569df984d0ca6272f8dd5dba55c5c716faf250bc1f209c41e76'
    archive = run.read(run.OUT)
    assert all(digest(k)==v for k,v in archive['pins'].items())
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from . import braking_credit as job

    core, = os.sched_getaffinity(0)
    with np.load(run.STATES) as data:
        states = dict(data)
    arena,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for step in range(-20,21):
                if cpu() > 40:
                    break
                dz = step/20000.
                row = dict(um=50*step, trials=[])
                for i, choices in CASES:
                    prior = archive['rows'][i]
                    batch = np.array([prior['rates'][k] for k in choices])
                    cut = cuts(hand,long,states,i)
                    start = t.A.shifted(arena,cut,dz) if step else cut
                    report,_,_ = drive.proof(job,(long,sim,arena),start,batch)
                    hits = report['approach'][:,18] == 1
                    for n,k in enumerate(choices):
                        hit = bool(hits[n])
                        legal = bool(report['legal'][n])
                        if dz in run.HEIGHTS:
                            base = prior['tests'][run.HEIGHTS.index(dz)]
                            assert legal == base['legal'][k] and hit == base['hit'][k]
                        row['trials'].append(dict(i=i, k=k, hit=hit, legal=legal,
                            radius_mm=1000*float(report['exit'][n][8]) if hit else None))
                rows.append(row)
                if not step%5:
                    print(step,round(cpu(),2),flush=True)
    finally:
        arena.close()
        stock.close()
    files = {Path(__file__),PLAN,run.OUT,run.STATES}
    with OUT.open('x') as stream:
        json.dump(dict(rows=rows,pins=pins(files),cpu=cpu()),stream,allow_nan=False,indent=2)
        stream.write('\n')


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
