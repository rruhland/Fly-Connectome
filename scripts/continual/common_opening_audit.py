"""CL1495. Recover exact support distances including outside-edge crossings."""
import json
from pathlib import Path

import numpy as np

from . import common_opening_score as study
from .common_opening import ROOT, support, fork, cue
from . import handle_reach_score as coordinates


def check(r,raw,test,where,answer):
    row = dict(seed=r['seed'])
    p = np.asarray(r['params'])
    original = np.asarray(r['commands'][:1])
    dx = np.array([0.,-1.,1.])
    split = answer['second']
    # Keep all offers. On a missing cue, only replay the original motion.
    new = (original if split is None else study.family(r,split).reshape(-1,*original.shape[1:]))
    tapes = np.unique(new,axis=0)
    ref = int(np.flatnonzero((tapes==original).all(axis=(1,2)))[0])
    base = test(p,original)[0]
    np.testing.assert_allclose(base[base[:,3]>0],r['checks'][0],atol=1e-7,rtol=0)
    observed = []
    signs = []
    speeds = []
    for s in (1,-1,0):
        q = p.copy()
        q[-4] *= s
        z = where(q,tapes,limit=3)
        assert (z[:,:2,3]>0).all()
        if s==1:
            np.testing.assert_allclose(z[ref,0,:2],raw['contacts'][0]['outgoing'][:2],atol=1.e-7,rtol=0)
        speeds.append(z[:,0,1])
        v = []
        for delta in dx if s else (0.,):
            q[-4] = s*p[-4]+delta
            h = test(q,original,limit=3)[0,1]
            v.append(bool(h[0]>.05 and h[1]>=.045))
        signs.append(v)
        if s:
            observed.append(1000*z[:,1,2])
    if split is not None:
        a = answer['cases']['second']
        assert (a['robust']['baseline']>=0)==all(signs[0]+signs[1])
        assert (a['nominal']['baseline']>=0)==(signs[0][0] and signs[1][0])
        assert (a['still_base']>=0)==signs[2][0]
    worst = np.max(observed,axis=0)
    return dict(**row,baseline=signs,n=len(tapes),initial_mm=float(worst[ref]),
                common_mm=float(worst.min()),separate_mm=float(np.min(observed,axis=1).max()),
                first_span_mm_s=float(np.ptp(speeds[0])*1000),
                spin_effect_mm_s=float(abs(speeds[0][ref]-speeds[1][ref])*1000),
                still=signs[2][0],robust=all(signs[0]+signs[1]),nominal=signs[0][0] and signs[1][0])


def summary(rows):
    return dict(n=len(rows),nominal=sum(r['nominal'] for r in rows),
                robust=sum(r['robust'] for r in rows),still=sum(r['still'] for r in rows),
                **{key:float(np.median([r[key] for r in rows])) for key in
                   ('initial_mm','common_mm','separate_mm','first_span_mm_s','spin_effect_mm_s')},
                possible={key:sum(r[key]<=76 for r in rows)
                          for key in ('initial_mm','common_mm','separate_mm')})


def main():
    files = {Path(__file__),Path(coordinates.__file__),Path(study.__file__)}
    details = {}
    with fork.runtime() as test,coordinates.radii(fork) as where:
        for panel in ('table',*support.PANELS):
            src = ROOT/f'{panel}.json'
            files.add(src)
            answers = json.loads(src.read_text())
            assert all(cue.sha256(Path(k).read_bytes()).hexdigest()==h for k,h in answers['pins'].items())
            rows = [check(r,raw,test,where,ans) for (r,raw),ans in
                    zip(study.inputs(panel,files),answers['rows'],strict=True)]
            details[panel] = dict(rows=rows,summary=summary(rows),initial=summary(rows[::len(rows)//4]))
            print(panel,details[panel]['summary'],details[panel]['initial'],flush=True)
    doc = dict(details=details,pins=cue.pins(files),cpu=support.cpu())
    with (ROOT/'audit.json').open('x') as f:
        json.dump(doc,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
