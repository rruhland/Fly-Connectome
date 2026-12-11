"""Measure when a moving paddle starts to predict the visible result of a stroke.

All input features use one public observation and the previous encoders.
Later observations supply labels only. Native contact times audit latency only.
"""
from pathlib import Path
import gzip
import json

import numpy as np

DATA = Path("artifacts/tt573_new_motor_effects/expanded")
BODY = Path("artifacts/tt395_relative_policy/body-map.npz")
OUT = Path("artifacts/tt602_motion")
GAPS = (.42, .24, .14, .08)


def feature(x, q, ref, last_q, pose, last_pose):
    """One current ball, encoder and calibrated paddle sample. No action ID."""
    b, v = x[:3], x[3:]
    p, n = pose[:3], pose[3:]
    sign = -1 if n[1] < 0 else 1
    n = sign*n
    dn = 60*(n - sign*last_pose[3:])
    speed = 60*(p-last_pose[:3])
    gap = (b-p)@n
    closing = n@(speed-v) - (b-p)@dn
    # Rate of change of the ball's signed distance from the moving face.
    rel = np.r_[b-p, v, n, dn, speed, gap, closing, closing*n, ref-q, q-last_q]
    return gap, np.r_[x, q, q-last_q, ref-q], rel


def extract(samples, previous, mapper):
    """Stop accepting input on the first visible exit. One crossing per gap."""
    poses = mapper.predict([previous, *[s['q'] for s in samples]])
    result = {}
    exit_values = []
    for i, s in enumerate(samples):
        if s['x'] is None:
            continue
        x = np.array(s['x'])
        if x[4] > .65:
            if -1.75 < x[1] < -.55:
                exit_values.append(x[3:])
                if len(exit_values) == 3:
                    break
            continue
        if exit_values:
            break
        if x[4] >= -.85:
            continue
        prev = previous if i == 0 else samples[i-1]['q']
        gap, raw, rel = feature(x, np.array(s['q'][:5]), np.array(s['ref'][:5]),
                                np.array(prev[:5]), poses[i+1], poses[i])
        for bound in GAPS:
            if gap <= bound and bound not in result:
                result[bound] = (s['t'], raw, rel)
    exit_velocity = np.median(exit_values, axis=0) if len(exit_values) >= 2 else None
    return result, exit_velocity


def records(mapper):
    manifest = json.loads((DATA/'independent-coverage.json').read_text())
    for i, src in enumerate(manifest['rows']):
        for j, choice in enumerate(src['choices']):
            with gzip.open(DATA/f'acq-{i:03}-{j:02}.json.gz') as stream:
                z = json.load(stream)
            if (z['protocol'], z['case'], z['intent_index'], z['target']['legal']) != (
                    manifest['protocol'], src['id'], j, choice['paid']):
                raise ValueError(f'Unexpected record {i}/{j}')
            # Never use the next receive for a missing exit. Ordinary clocks
            # run at 60 Hz, with the original cue already on the incoming side.
            sample, velocity = extract(z['public_suffix'][:36], z['cut']['prev'], mapper)
            contact = next((60*e['time'] for e in z['events'] if e['kind']=='contact'
                            and e.get('side')==1 and 60*e['time']>=z['cut']['t']), None)
            yield src['parent'], j, sample, velocity, float(choice['paid']), contact


def crossfit(x, y, group):
    """Hold out an entire parent including all counterfactual actions."""
    out = np.zeros_like(y, dtype=float)
    for g in np.unique(group):
        held = group == g
        support = x[~held]
        mu = support.mean(axis=0)
        z = (x-mu)/np.maximum(support.std(axis=0), 1e-6)
        base = y[~held].mean(axis=0)
        train = z[~held]
        w = np.linalg.solve(train.T@train + 10*np.eye(z.shape[1]),
                            train.T@(y[~held]-base))
        out[held] = base+z[held]@w
    return out


def score(records, bound):
    found = [r for r in records if bound in r[2]]
    leads = [c-s[bound][0] for _, _, s, _, _, c in found if c is not None]
    group = np.array([r[0] for r in found])
    action = np.array([r[1] for r in found])
    legal = np.array([r[4] for r in found])
    seen = np.array([r[3] is not None for r in found])
    velocity = np.array([r[3] for r in found if r[3] is not None])
    summary = dict(crossings=len(found), visible=len(velocity), touched=len(leads),
                   late=int(np.sum(np.array(leads)<=1e-8)), lead_quantiles=np.quantile(leads,[.1,.5,.9]).tolist(),
                   legal=int(sum(legal)))
    # Baseline uses the training mean outside each held release.
    for name, index in [('constant', None), ('joint', 1), ('relative', 2)]:
        x = (np.zeros((len(found),1)) if index is None else
             np.array([r[2][bound][index] for r in found]))
        forecast = crossfit(x, legal, group).clip(0,1)
        flight = crossfit(x[seen], velocity, group[seen])
        errors = []
        for g in np.unique(group):
            ix = np.flatnonzero(group[seen]==g)
            if len(ix)<2 or action[seen][ix[0]] != 0:
                continue
            err = flight[ix]-velocity[ix]
            errors.append(np.mean((err[1:]-err[0])**2, axis=0))
        summary[name] = dict(brier=float(np.mean((legal-forecast)**2)),
            exit_rmse=np.sqrt(np.mean((flight-velocity)**2, axis=0)).tolist(),
            paired_roots=len(errors), change_rmse=np.sqrt(np.mean(errors,axis=0)).tolist())
    return summary


def main():
    from .tt395_optical_board import BodyMap
    rows = list(records(BodyMap(BODY)))
    out = dict(n=len(rows), parents=len(set(r[0] for r in rows)),
               by_gap={str(b):score(rows,b) for b in GAPS})
    OUT.mkdir(exist_ok=True)
    (OUT/'motion.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
