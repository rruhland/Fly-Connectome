"""Recount public events and compare only physically matched incoming frames."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import gzip
import json

import numpy as np

ROOT = Path('artifacts/tt1175_camera_controls')
PLAN = ROOT/'protocol.json'
REFERENCE = Path('artifacts/tt1054_wrist_streaks')
DEFAULT = Path('artifacts/tt937_public_player/before_confirmation.json')
FIT57 = Path('artifacts/tt1051_wrist_course/calibration.json')
FIT134 = Path('artifacts/tt1110_common_body/long.json')


def read(path):
    with (gzip.open if path.suffix == '.gz' else open)(path, 'rt') as f:
        return json.load(f)


def digest(obj):
    body = obj.read_bytes() if isinstance(obj, Path) else json.dumps(
        obj, separators=(',', ':'), sort_keys=True, allow_nan=False).encode()
    return sha256(body).hexdigest()


def audit(game, deck, cap):
    i = game['index']
    first = deck['assessment'][i]
    count, opening, received = 0, [], None
    for j, pt in enumerate(game['points']):
        if j:
            rng = np.random.default_rng([deck['seed'], i+1, j])
            assert pt['card']['id'] == int(rng.choice(deck['continuation_ids']))
            assert pt['card']['seed'] == int(rng.integers(1, 2**30))
            assert pt['card']['reply_seed'] == int(rng.integers(1, 2**30))
        else:
            assert pt['card'] == first and pt['shot'] == deck['shots'][str(first['id'])]
        assert pt['point_index'] == j and pt['shot']['id'] == pt['card']['id']
        cmds = np.asarray(pt['actions'])
        assert len(pt['trace']) == len(cmds) and cmds.shape[1] == 6
        assert np.abs(cmds).max() <= .8 and np.abs(cmds[:, 5]).max() < 1.e-10
        events = pt['events']
        awards = [e for e in events if e['kind'] == 'legal_return']
        assert all(e['side'] == (-1)**k for k, e in enumerate(awards))
        assert pt['counted_times'] == [e['time'] for e in awards[2::2]]
        assert pt['score'] == len(pt['counted_times'])
        count += pt['score']
        if received is None:
            for event in events:
                opening.append(event)
                if event['kind'] == 'legal_return' and event['side'] == -1:
                    received = pt
                    break
        if count == cap:
            assert pt['reason'] == 'cap' and awards[-1]['step'] == len(cmds)
        else:
            terminal, = [e for e in events if e['kind'] in ('point', 'let')]
            assert terminal['step'] == len(cmds)
            if terminal['kind'] == 'let':
                reason = 'let'
            elif len(awards) < 2:
                reason = 'no_playable_feed'
            else:
                reason = 'arm_fault' if terminal['winner'] == -1 else 'opponent_miss'
            assert reason == pt['reason']
        assert (pt['reason'] in ('cap', 'arm_fault')) == (j+1 == len(game['points']))
    assert count == game['returns'] <= cap and received is not None
    return digest(opening), received


def inputs(pt):
    # Limit the metric to the first approach and end at first near contact.
    end = next((e['step'] for e in pt['events'] if e['kind']=='contact' and e['side']==1),
               len(pt['trace']))
    return {i:r for i,r in enumerate(pt['trace'][:end])
            if -1.53 <= r['evaluation'][1] <= -.5 and r['evaluation'][4] < -1.1}


def optical(role, rows):
    present = [r for r in rows if r['estimates'][role] is not None]
    errors = np.array([np.subtract(r['estimates'][role], r['evaluation']) for r in present])
    def summary(offset, scale):
        return (np.percentile(scale*np.linalg.norm(errors[:,offset:offset+3], axis=1), [50,90]).tolist()
                if len(errors) else None)
    return dict(ticks=len(rows), estimates=len(present), position_mm=summary(0,1000),
                velocity_mps=summary(3,1))


def pair(left, right, data, points):
    n = min(len(data[k]['scores']) for k in (left, right))
    rows = {left:[], right:[]}
    for i in range(n):
        a,b = (points[k][i] for k in (left,right))
        assert a[0] == b[0]
        xa, xb = inputs(a[1]), inputs(b[1])
        for t in sorted(xa.keys() & xb.keys()):
            assert xa[t]['evaluation'] == xb[t]['evaluation']
            rows[left].append(xa[t])
            rows[right].append(xb[t])
    common = [i for i in range(len(rows[left]))
              if all(v[i]['estimates'][k] is not None for k, v in rows.items())]
    return dict(n=n, scores={k:data[k]['scores'][:n] for k in rows},
                optical={k:optical(k,v) for k,v in rows.items()},
                both_observed={k:optical(k,[v[i] for i in common]) for k,v in rows.items()})


def review():
    p, deck = read(PLAN), read(REFERENCE/'protocol.json')['deck']
    assert all(digest(Path(f)) == h for f,h in p['pins'].items())
    results, points = {}, {}
    for role in p['roles']:
        previous = read(DEFAULT)
        scores, labels, checked, outcomes, proofs = [], [], [], [], []
        hardware = None
        for i in p['indices']:
            f = ROOT/f'{role}-{i:02}.json.gz'
            if not f.exists():
                break
            d = read(f)
            assert d['protocol'] == digest(PLAN) and d['role'] == role and d['index'] == i
            assert d['before'] == digest(previous) and d['end']['rule'] == previous['rule']
            previous = d['end']
            if hardware is None:
                hardware = d['hardware']
            assert hardware == d['hardware']
            expected = None if role == 'fixed' else digest(FIT134 if role == 'common134' else FIT57)
            assert d['fit'] == expected
            op, pt = audit(d, deck, p['cap'])
            proofs.append((op,pt))
            scores.append(d['returns'])
            labels.append(deck['assessment'][i]['id'])
            last = d['points'][-1]
            endings = [e['reason'] for e in last['events'] if e['kind']=='point']
            outcomes.append('cap' if last['reason']=='cap' else endings[-1])
            checked.append(dict(sha256=digest(f), opening=op,
                                controls=sum(len(r['actions']) for r in d['points'])))
        if scores:
            assert (hardware['gap_m'] < 0) == (role=='old57')
            points[role] = proofs
            results[role] = dict(scores=scores, total=sum(scores), median=median(scores),
                                 caps=scores.count(p['cap']), zeros=scores.count(0), assignments=labels,
                                 endings=outcomes, hardware=hardware, timing=previous['state']['n'],
                                 checked=checked)
    if {'common134','fixed'} <= results.keys():
        assert results['common134']['hardware'] == results['fixed']['hardware']
    if {'old57','neck57'} <= results.keys():
        for k in ('aperture','fovy','module_g','axes'):
            assert results['old57']['hardware'][k] == results['neck57']['hardware'][k]
    pairs = {}
    for a,b in (('old57','neck57'),('neck57','common134'),('common134','fixed')):
        if a in results and b in results:
            pairs[a+'-'+b] = pair(a, b, results, points)
    reference = read(REFERENCE/'paired.json')['results']['online']['scores']
    return dict(protocol=digest(PLAN), script=digest(Path(__file__)), results=results, matched=pairs,
                historical_online=[min(p['cap'], score) for score in reference])


if __name__ == '__main__':
    summary = review()
    (ROOT/'summary.json').write_text(json.dumps(summary, separators=(',', ':'))+'\n')
    print({k:v['scores'] for k,v in summary['results'].items()})
    print(summary['matched'])
