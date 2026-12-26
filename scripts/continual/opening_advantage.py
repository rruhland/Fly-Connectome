"""CL1545. Learn the relative value of changing the early effort."""
import json
from pathlib import Path

import numpy as np

from . import stopping_room as control, contact_budget as scoring, stopping_reversals as turns
from .stopping_room import pitch, sim, source, third

ROOT = Path('artifacts/cl1545_opening_advantage')
OFFSETS = (0., -.75, .75, -1.5, 1.5)
ROLES = ('history', 'no_flight', 'no_memory', 'mean', 'guard', 'archive', 'best_fixed', 'upper')


def revised(t):
    e = t['effect']
    return bool(e['n'] == 1 and e['request'] and e['ratio'] is not None)


def lesson(record):
    """Only the preceding completed history supplies the optical residuals."""
    c = next((t['choice'] for t in record['trace'] if t['choice'] and revised(t)), None)
    arc = pitch.bounce_value.read(record['detections'])[0]
    return (None if c is None else c['ratio'], None if arc is None else arc['rise_mm'])


def features(t, origin, body, previous):
    a, b = previous
    opening = t['opening']
    h = t['choice']['originalH']
    f = opening['rise']/opening['ratio']
    x = [(h-8)/1.5, (f-2.1)/.25, np.mean(origin)/12]
    return np.clip(np.r_[1., x, (np.array(body)-.65)/.30,
                         0. if a is None else (a-.69)/.12,
                         0. if b is None else (b-70)/45, float(a is not None), float(b is not None)], -2, 2)


def movements(r, record, base, follow):
    """One offset per release. Revert to the updated public clock at the first revision."""
    origin = np.array(record['prefix']['origin'][1:4])/pitch.STEP
    assert np.array_equal(origin, r['params'][111:114])
    body = record['local_body']
    start, stop = r['start'], r['stop']
    archive = np.array(r['commands'][0])
    out = np.tile(archive, (len(OFFSETS)+2, 1, 1))
    u = v = np.zeros((len(out), 3))
    early = True
    for j in range(start, stop):
        t = record['trace'][16+j]
        early = early and not revised(t)
        candidate = []
        for i, delta in enumerate((*OFFSETS, 0., 0.)):
            if early and delta:
                c = t['choice']
                assert c['period'] is None and not t.get('renewed')
                frame = dict(t, choice=dict(c, h=c['h']+delta))
            else:
                frame = t
            spec = pitch.prepare(frame, body, base, follow)
            candidate.append(pitch.advance(spec, u[i:i+1], v[i:i+1], 0.)[0])
        delta = np.array(candidate)
        delta[:-2] = control.safe(delta[:-2], u[:-2], origin)
        y = np.clip(np.clip(u+delta, -34, 34)+origin, -34, 34)
        out[:, j, 1:4] = y
        v, u = y-origin-u, y-origin
    out[:, stop:, 1:4] = (u+origin)[:, None]
    assert not early
    np.testing.assert_array_equal(out[-2], archive)
    out[-1, start:] = r['params'][110:115]
    return out


def details(r, record, previous, test, base, follow):
    start, stop = r['start'], r['stop']
    first = record['trace'][16+start]
    assert first['choice'] and not revised(first)
    x = features(first, np.asarray(record['prefix']['origin'][1:4])/pitch.STEP, record['local_body'], previous)
    u = movements(r, record, base, follow)
    delta = np.diff(u[:-2, :, 1:4], axis=1, prepend=u[:-2, :1, 1:4])
    change = abs(np.diff(delta, axis=1, prepend=delta[:, :1]))
    assert np.max(abs(delta)) <= 8
    assert np.max(change[:, start:r['k']]) <= 7 and np.max(change[:, r['k']:stop]) <= 4
    halt = change[:,stop].max(axis=1).tolist()
    params = list(sim.conditions(r, np.array(r['original'])))
    assert len(params) == 6
    h = np.stack([test(p, u) for p in params])
    archive = h[0, -2]
    np.testing.assert_allclose(archive[archive[:, 3] > 0], r['checks'][0], atol=1.e-7, rtol=0.)
    deadline = (r['stop']+params[0][107])/30
    powers = scoring.counts(h, deadline)
    visible = (h[..., 3] > 0) & (h[..., 3] < deadline)
    rises = h[:, :, 1:4, 1]*visible[:, :, 1:4]
    costs, fast, travel, jerk = [], [], [], []
    for tape in u:
        issued = tape[start-1:stop]
        measured = sim.measured(params[0], tape)[start:stop+1]
        costs.append(float(np.mean(np.diff(issued[:, 1:4], n=2, axis=0)**2)))
        fast.append(len(turns.events(measured)))
        travel.append(float(np.linalg.norm(np.diff(issued, axis=0), axis=1).sum()*pitch.STEP))
        den = np.linalg.norm(np.diff(measured, axis=0))
        jerk.append(float(np.linalg.norm(np.diff(measured, axis=0, n=3))*900/den) if den else 0.)
    reward = powers.mean(0)+.10*np.minimum(rises/.06, 1.25).sum(2).mean(0)-.008*np.array(costs)
    return dict(seed=r['seed'], group=r['group'], offer=r['offer'], x=x.tolist(),
                reward=reward.tolist(), powers=powers.tolist(), ordinary=visible[0].sum(1).tolist(),
                rises=rises[0].tolist(), fast=fast, travel=travel, jerk=jerk, cost=costs,
                halt=halt, changed=[int(np.count_nonzero(np.any(v != u[0], axis=1))) for v in u])


def fit(train):
    x = np.array([d['x'] for d in train])
    y = np.array([d['reward'][:len(OFFSETS)] for d in train])
    y -= y[:, [0]]
    return np.linalg.solve(x.T@x+3*np.eye(x.shape[1]), x.T@y), y.mean(0)


def choose(w, mean, x):
    all_inputs = np.tile(x, (3, 1))
    all_inputs[1, 7:] = 0
    all_inputs[2, 4:] = 0
    decisions = np.vstack([all_inputs@w, mean])
    return decisions.argmax(1).tolist()


def grade(train, test):
    w, mean = fit(train)
    powers = np.array([d['powers'][0] for d in test])
    fixed = int(powers[:, :len(OFFSETS)].sum(0).argmax())
    for j, d in enumerate(test):
        d['choice'] = choose(w, mean, d['x'])+[0, len(OFFSETS), fixed,
                                              int(powers[j, :len(OFFSETS)].argmax())]
    idx = np.arange(len(test))[:, None], np.array([d['choice'] for d in test])
    hits = powers[idx]
    result = {}
    for name, mask in [('first', [0]), ('opening', [0, 1]), ('change', [2, 3]),
                       ('return', [4, 5]), ('all', range(6))]:
        k = [i for i, d in enumerate(test) if d['offer'] in mask]
        result[name] = hits[k].sum(0).tolist()
    for field in ('fast', 'ordinary', 'travel', 'jerk'):
        a = np.array([d[field] for d in test])[idx]
        result[field] = (a.sum(0) if field in ('fast', 'ordinary') else a.mean(0)).tolist()
    result.update(pairs=(hits>=2).sum(0).tolist(), triples=(hits>=3).sum(0).tolist(),
                  gained=[d['seed'] for d, a in zip(test, hits) if a[0]>a[4]],
                  displaced=[d['seed'] for d, a in zip(test, hits) if a[0]<a[4]],
                  fixed=fixed, by_offset=powers.sum(0).tolist())
    return dict(w=w.tolist(), mean=mean.tolist(), stats=result)


def main(output=ROOT/'results.json'):
    files = [Path(__file__), ROOT/'PROTOCOL.md', source.PREFIX, third.PREFIX, pitch.BASE, pitch.FOLLOW,
             pitch.fork.CONTACT, pitch.fork.sim.CPP, Path('scripts/continual/arc_crossing.py'), *(Path(m.__file__) for m in
             (source, third, control, pitch, scoring, turns, sim, pitch.fork, pitch.bounce_value,
              pitch.bounce_value.eye, pitch.job, sim.motion))]
    base, follow = json.loads(pitch.BASE.read_text()), json.loads(pitch.FOLLOW.read_text())['w']
    train, evaluation, history = [], [], {}
    with pitch.fork.runtime() as test:
        for label, r, record in control.cases(files):
            key = label, r['group']
            assert r['seed']==record['seed']
            row = details(r, record, history.get(key, (None, None)), test, base, follow)
            row.update(panel=label, lesson=lesson(record))
            history[key] = row['lesson']
            (evaluation if label=='CL1519' else train).append(row)
    assert len(train)==32 and len(evaluation)==24
    assert not {d['seed'] for d in train} & {d['seed'] for d in evaluation}
    result = grade(train, evaluation)
    print(result['stats'])
    result.update(roles=ROLES, offsets=OFFSETS, train=train, evaluation=evaluation,
                  cpu=pitch.job.cpu(), pins=source.pins(files))
    with output.open('x') as f:
        json.dump(result, f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
