"""CL1567. Exhaustive authority of one joint-velocity intervention on recorded optics."""
from copy import deepcopy
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import lift_timing_score as screen
from .lift_timing_score import ROOT, STEP, pitch, joint, law, fork, source, store, active, body, contact

TARGETS = np.asarray(list(product(range(-8, 9), repeat=3)))
EVENTS = ('before', 'transition')


def event(trace, mode):
    for i, t in enumerate(trace):
        c = t['choice']
        if not c:
            continue
        if mode == 'transition' and c['period'] is not None:
            return i
        e = t['effect']
        if (mode == 'before' and e['n'] == 1 and e['request'] and e['ratio'] is not None
                and 0 < c['originalH'] <= 1):
            return i
    return None


def choices(origin, position, velocity, action, limit):
    """Map every integer request to an admissible increment. Zero is the unedited action."""
    clipped = np.clip(TARGETS, velocity-limit, velocity+limit)
    actions = np.vstack((action, joint.safe(clipped, position, origin)))
    legal = np.unique(actions, axis=0)
    _, keep, index = np.unique(actions, axis=0, return_index=True, return_inverse=True)
    assert np.array_equal(actions[keep], legal) and np.max(abs(legal-velocity)) <= limit
    return legal, keep, index.reshape(-1)


def propagate(r, trace, cut, model, follow):
    tape = np.array(r['tape'])
    if cut is None:
        return tape[None], np.array([0]), np.zeros(len(TARGETS)+1, int), np.zeros(1, int)
    origin = np.array(r['params'][111:114])
    u = tape[cut-1, 1:4]-origin
    v = np.diff(tape[cut-2:cut, 1:4], axis=0)[0]
    action = tape[cut, 1:4]-origin-u
    limit = 7 if trace[cut]['choice']['period'] is None else 4
    steps, keep, idx = choices(origin, u, v, action, limit)
    cost = abs(steps-action).sum(axis=1)
    output = np.broadcast_to(tape, (len(steps), *tape.shape)).copy()
    u, v = u+steps, steps
    output[:, cut, 1:4] = origin+u
    for i in range(cut+1, r['stop']):
        t = trace[i]
        spec = pitch.prepare(t, t['choice']['body'], model, follow)
        dv = joint.safe(pitch.advance(spec, u, v, 0.), u, origin)
        assert abs(dv-v).max() <= spec[-1]
        u, v = u+dv, dv
        output[:, i, 1:4] = origin+u
    output[:, r['stop']:, 1:4] = (origin+u)[:, None]
    np.testing.assert_array_equal(output[idx[0]], tape)
    assert abs(output).max() <= 34 and abs(output[:, :, 1:4]-origin).max() <= 34
    assert abs(np.diff(output, axis=1)).max() <= 8
    return output, keep, idx, cost


def select(hits, cost):
    valid = (hits >= hits[:, :1]).all(0)
    score = np.where(valid, hits.sum(0), -1)
    return int(np.argmin(np.where(score == score.max(), cost.sum(0), np.inf)))


def live(r, trace, cut, target, profile, model, follow):
    p, tape = np.array(r['params']), np.array(r['tape'])
    if r['start'] is None:
        return tape
    origin = p[111:114]
    profile.begin()
    u = v = np.zeros(3)
    for j in range(r['start'], r['stop']):
        q = body.measured(p, tape[:j])[-1, 1:4]
        response = profile.read(STEP*np.floor(q/STEP+.5))
        spec = pitch.prepare(trace[j], response, model, follow)
        delta = pitch.advance(spec, u[None], v[None], 0.)[0]
        if j == cut and target:
            delta = np.clip(TARGETS[target-1], v-spec[-1], v+spec[-1])
        step = joint.safe(delta, u, origin)
        assert abs(step-v).max() <= spec[-1]
        profile.accept(step*STEP)
        u, v = u+step, step
        tape[j, 1:4] = origin+u
    tape[r['stop']:, 1:4] = origin+u
    return tape


def search(reissue, data, mode, model, follow):
    records, cost, runs = [], [], []
    for r, trace, _ in data:
        cut = event(trace, mode)
        u, keep, idx, distance = propagate(r, trace, cut, model, follow)
        h = reissue(r['params'], u, law.calibration(r['history'], .62, 2., 0.))
        n = contact.counts(h[None], r['deadline'])[0]
        baseline = h[idx[0]]
        np.testing.assert_allclose(baseline[baseline[:, 3] > 0], r['records'][r['history']]['impacts'],
                                   atol=1e-8, rtol=0)
        assert n[idx[0]] == r['records'][r['history']]['hits'][0]
        best = int(np.argmin(np.where(n == n.max(), distance, np.inf)))
        delta = u[best, cut, 1:4]-u[idx[0], cut, 1:4] if cut is not None else np.zeros(3, int)
        saved = dict(panel=r['history'], seed=r['seed'], g=r['group'], cut=cut, legal=len(n),
                     base=int(n[idx[0]]), best=int(n[best]), best_target=int(keep[best]),
                     gained=int((n > n[idx[0]]).sum()), lost=int((n < n[idx[0]]).sum()),
                     delta=delta.tolist(), contacts=h[best, :4].tolist())
        records.append(saved)
        runs.append(n[idx])
        cost.append(distance[idx])
    cost, runs = np.stack(cost), np.stack(runs)
    setups = np.array([r['g'] for r in records])
    full = select(runs, cost)
    chosen = [select(runs[setups != g], cost[setups != g]) for g in range(4)]
    print(mode, 'baseline', runs[:, 0].sum(), 'best', runs.max(1).sum(), 'common', runs[:, full].sum(),
          'held', sum(a[chosen[g]] for g, a in zip(setups, runs)), 'cpu', body.cpu_time(), flush=True)
    for d, n, (r, trace, session) in zip(records, runs, data, strict=True):
        target = chosen[r['group']]
        d.update(common=int(n[full]), held=int(n[target]))
        live_tapes = np.array([live(r, trace, d['cut'], k, deepcopy(session), model, follow)
                               for k in (0, d['best_target'], target)])
        np.testing.assert_array_equal(live_tapes[0], r['tape'])
        variants = []
        for spin in (0, -1, 1):
            p = np.array(r['params'])
            p[-4] += spin
            variants.append(reissue(p, live_tapes, law.calibration(r['history'], .62, 2., 0.)))
        h = np.stack(variants)
        powers = contact.counts(h, r['deadline'])
        assert powers[0, 0] == d['base']
        d['runs'] = powers.tolist()
        d['active_contacts'] = h[0, :, :4].tolist()
        if r['start'] is not None:
            d['motion'] = [contact.paired_lift.motion(np.array(r['params']), a, r['start'], r['stop'])
                           for a in live_tapes]
    return dict(records=records, common=full, selected=chosen)


def main():
    src = ROOT/'results.json'
    inputs = [Path(p) for p in json.loads(src.read_bytes())['pins']]
    assert store.pins(inputs) == json.loads(src.read_bytes())['pins']
    inputs.extend([src, Path(__file__), ROOT/'FOLLOWUP.md'])
    model = json.loads(pitch.BASE.read_bytes())
    follow = json.loads(pitch.FOLLOW.read_bytes())['w']
    data = []
    for panel in source.PANELS:
        for g in range(4):
            path = source.ROOT/f'part-{g}.json.gz'
            records = json.loads(gzip.decompress(path.read_bytes()))['rows']
            batch = [r for r in records if r['player'] == 'zero' and r['history'] == panel]
            public = json.loads(gzip.decompress(active.path(g, panel, 'zero').read_bytes()))[:-1]
            session = joint.Session('instant')
            for r, z in zip(batch, public, strict=True):
                trace = z['trace'][16:]
                data.append((r, trace, deepcopy(session)))
                tape, _ = screen.branch(r, trace, 'base', session, model, follow)
                np.testing.assert_array_equal(tape, r['tape'])
    with law.runtime(fork) as reissue:
        events = {m:search(reissue, data, m, model, follow) for m in EVENTS}
    out = dict(events=events, pins=store.pins(inputs), cpu=body.cpu_time())
    with (ROOT/'opportunity.json').open('x') as f:
        json.dump(out, f, allow_nan=False)
        f.write('\n')
    print('CPU', out['cpu'])


if __name__ == '__main__':
    main()
