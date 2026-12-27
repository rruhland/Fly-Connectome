"""CL1687. Grade same-height wins, conditional switches and paired opportunities."""
from pathlib import Path
import json

import numpy as np

from . import rally_transfer_native as run, award_pan_score as baseline
from .rally_transfer import ROOT, ROLES, CHOICES
from .rally_transfer_native import digest, pins, capture, pan

RESULTS = ROOT/'results.json'
TOP = dict(ordinary=0, translated=1, **{k:2+i*CHOICES for i,k in enumerate(ROLES)})
COUNT = 2 + len(ROLES)*CHOICES


def motion(r, record, before, limits, n):
    """Include the entire preparatory pan change in the motion costs."""
    start, cue = pan.window(record)
    prefix = np.array(record['actions'][start-1:cue])[:, :5]
    prefix[1:1+pan.WIDTH] = pan.pulse(r['offset'], limits)
    history = np.vstack((record['obs'][start-1][2], before[:cue-start]))
    values = []
    for u,q in zip(r['rates'], r['q'], strict=True):
        a = np.vstack((prefix, u[:n]))
        b = np.vstack((history, q[:n]))
        assert a.shape == b.shape and n >= 5
        values.append(baseline.motion(a, b))
    return values


def detail(trials, records, source, states):
    rows = trials['rows']
    limit = len(rows) // 6 * 6
    branches = []
    limits = np.array(source['limits'])
    for i in range(0, limit, 3):
        record, old = records[i//3], source['rows'][i//3]
        arms = []
        n = min(len(q) for r in rows[i:i+3] for q in r['q'])
        for j,d in enumerate(pan.OFFSETS):
            r = rows[i+j]
            assert r['id'] == old['id'] == states['id'][i+j]
            assert r['shift'] == old['offset'] == states['shift'][i+j]
            assert d == r['offset'] == states['offset'][i+j]
            assert np.shape(r['rates']) == (COUNT, 72, 5)
            for k,role in enumerate(ROLES):
                a = np.asarray(r['rates'][TOP[role]:TOP[role]+CHOICES])
                budget = np.asarray(trials['budgets'][role])
                assert np.all(abs(a)*limits[0] <= budget+1.e-12)
            assert [t['height'] for t in r['tests']] == list(run.HEIGHTS)
            wins = np.array([t['legal'] for t in r['tests']]).T
            hits = np.array([t['hit'] for t in r['tests']]).T
            assert not np.any(wins & ~hits)
            metrics = motion(r, record, states['before'][i+j], limits, n)
            arms.append([dict(wins=w.tolist(), hit=h.tolist(), stable=bool(w.all()), motion=m)
                         for w,h,m in zip(wins, hits, metrics, strict=True)])
        branches.append(dict(id=old['id'], shift=old['offset'], common=n, arms=arms,
                             warning=bool(old['radius'] > pan.meeting.THRESHOLD)))
    return branches


def contrast(current, prior):
    a = np.array([x['wins'] for x in prior])
    b = np.array([x['wins'] for x in current])
    return dict(gained=(b & ~a).sum(0).tolist(), lost=(a & ~b).sum(0).tolist(),
                stable_gain=int(sum(b.all(1) & ~a.all(1))),
                stable_loss=int(sum(a.all(1) & ~b.all(1))))


def score(branches, j, role, gate):
    idx = TOP[role]
    old = [r['arms'][0][0] for r in branches]
    usual = [r['arms'][j][0] for r in branches]
    proposed = [r['arms'][j][idx if not gate or r['warning'] else 0] for r in branches]
    repaired = [r['id'] for r,x,y in zip(branches,old,proposed,strict=True)
                if not x['hit'][0] and y['stable']]
    return dict(offset=pan.OFFSETS[j], role=role, gate=gate,
                legal=np.sum([p['wins'] for p in proposed], axis=0).tolist(),
                hit=np.sum([p['hit'] for p in proposed], axis=0).tolist(),
                stable=sum(p['stable'] for p in proposed),
                stable_miss_repairs=repaired, unshifted=contrast(proposed,old),
                same_offset=contrast(proposed,usual),
                motion={k:float(np.mean([p['motion'][k] for p in proposed]))
                        for k in old[0]['motion']})


def opportunities(branches):
    """Keep a single pre-cue offset for both replies. Choose endings in hindsight."""
    res = []
    for a,b in zip(branches[::2], branches[1::2], strict=True):
        assert a['id'] == b['id'] and a['shift'] == 0 and b['shift'] == 6
        assert not a['arms'][0][0]['hit'][0] and b['arms'][0][0]['hit'][0]
        for j,d in enumerate(pan.OFFSETS):
            def choices(r):
                legal = [k for k,x in enumerate(r['arms'][j]) if x['wins'][0]]
                stable = [k for k,x in enumerate(r['arms'][j]) if x['stable']]
                return dict(nominal=legal, stable=stable)
            first, second = choices(a), choices(b)
            res.append(dict(id=a['id'], offset=d, miss=first, sibling=second,
                            pair=bool(first['stable'] and second['stable'])))
    return res


def summary(branches):
    if not branches:
        return dict(scores=[], opportunities=[], advance=[])
    scores = []
    advance = []
    for j,d in enumerate(pan.OFFSETS):
        scores.extend(score(branches,j,k,False) for k in TOP)
        gated = {k:score(branches,j,k,True) for k in list(TOP)[1:]}
        scores.extend(gated.values())
        candidate = gated['learned']
        if (len(candidate['stable_miss_repairs']) >= 2
            and candidate['unshifted']['stable_loss'] == 0
            and all(candidate['stable'] > gated[k]['stable'] for k in ('command','rotated'))):
            advance.append(d)
    return dict(scores=scores, opportunities=opportunities(branches), advance=advance)


def main():
    if RESULTS.exists():
        raise FileExistsError(RESULTS)
    trials = run.read(run.OUT)
    assert all(digest(k) == v for k,v in trials['pins'].items())
    records, source = capture.archives()
    with np.load(run.STATES) as data:
        branches = detail(trials, records, source, data)
    report = summary(branches)
    report.update(branches=branches, graded=len(trials['rows'])*COUNT*len(run.HEIGHTS),
                  incomplete=len(trials['rows'])%6,
                  pins=pins({run.OUT, Path(__file__), Path(baseline.__file__),Path(capture.history.__file__)}))
    RESULTS.write_text(json.dumps(report,separators=(',', ':'),allow_nan=False)+'\n')
    for r in report['scores']:
        print(r['offset'],r['role'],r['gate'],r['hit'],r['legal'],r['stable'],r['stable_miss_repairs'])
    print('paired',[(x['id'],x['offset']) for x in report['opportunities'] if x['pair']])
    print('advance',report['advance'])


if __name__=='__main__':
    main()
