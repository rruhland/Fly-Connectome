"""Post hoc, grade-only comparison with earlier spatial corrections on CL914."""
import json
from pathlib import Path

import numpy as np

from .stroke_phase_native import ROOT, read, pins

SPATIAL = Path('artifacts/cl1837_after_bounce/challenge.json.gz')
OUT = ROOT/'diagnosis.json'


def forecast(rows):
    active = [r for r in rows if r['obs']]
    hit = np.array([r['hits'][0][0] for r in active])
    legal = np.array([r['wins'][0][0] for r in active])
    # Use exactly the public features supplied to the actor, including clipping.
    planned = 50*np.array([r['obs']['optical'][4:7] for r in active])
    a = np.asarray([r['approach'][0] for r in active])
    delta = 1000*(a[:, 1:4]-a[:, 4:7])
    normal = a[:, 7:10]
    measured = delta-normal*np.sum(normal*delta, axis=1)[:, None]
    x, y = [np.linalg.norm(z, axis=1) for z in (planned, measured)]
    cosine = np.sum(planned*measured, axis=1)/(x*y)
    error = np.linalg.norm(planned-measured, axis=1)
    diff = x[~hit, None]-x[hit]
    out = dict(auc=float(np.mean((diff > 0)+.5*(diff == 0))))
    for name, subset in (('legal', legal), ('touch_only', hit & ~legal), ('no_touch', ~hit)):
        out[name] = dict(n=int(subset.sum()), planned_mm=float(np.median(x[subset])),
                         observed_mm=float(np.median(y[subset])), error_mm=float(np.median(error[subset])),
                         cosine_min=float(cosine[subset].min()), cosine_median=float(np.median(cosine[subset])))
    return out


def compare(data, old):
    rows = []
    for r, s in zip(data['rows'], old, strict=True):
        assert (r['uid'], r['j'], r['i']) == (s['case'], s['j'], s['i'])
        assert r['base'] == s['tapes'][0] and r['approach'][0] == s['approach'][0]
        if r['hits'][0][0] or not r['obs']:
            continue
        idx = s['index']['fresh']
        fresh = s['details']['fresh']
        a, b = [np.array(s['approach'][i]) for i in (0, idx)]
        gap = np.array(fresh['tangent'])
        change = 1000*(b[4:7]-a[4:7])
        lower = a[11:13]-np.asarray(data['limits'])[1, 1:3]
        rows.append(dict(i=r['i'], j=r['j'], changed=bool(idx), touched=s['hits'][0][idx],
                         legal=s['wins'][0][idx], movement_mm=float(np.linalg.norm(change)),
                         projected_mm=float(change@gap/np.linalg.norm(gap)), target_mm=(gap*1000).tolist(),
                         lower_clearance_rad=lower.tolist(), movement_xyz=change.tolist(),
                         dt_ms=float(1000*(b[0]-a[0]))))
    changed = [r for r in rows if r['changed']]
    return dict(n=len(rows), changed=len(changed), added_hits=sum(r['touched'] for r in changed),
                legal=sum(r['legal'] for r in changed),
                displacement_mm=float(np.median([r['movement_mm'] for r in changed])),
                projected_mm=float(np.median([r['projected_mm'] for r in changed])),
                rows=rows)


def run():
    inputs = [ROOT/f'panel_{i}.json.gz' for i in (909, 914)]
    practice, challenge = map(read, inputs)
    old = [s for s in read(SPATIAL)['rows'] if s['panel'] == 914]
    result = dict(practice=forecast(practice['rows']), challenge=forecast(challenge['rows']),
                  spatial=compare(challenge, old), pins=pins([Path(__file__), *inputs, SPATIAL]))
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    run()
