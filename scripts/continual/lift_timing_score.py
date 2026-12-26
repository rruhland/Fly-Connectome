"""CL1567. Reissue each branch with its own live encoder feedback and recorded optics."""
from copy import deepcopy
import gzip
import json
from pathlib import Path

import numpy as np

from . import flight_exchange as source, lift_timing as rule, stopping_room as joint
from .flight_exchange import active, contact, body, fork, law, store
from .stopping_room import pitch, STEP

ROOT = Path('artifacts/cl1567_lift_timing')
ROLES = ('base', 'carry', 'prior', 'exchange', 'reset')


def lag(session):
    return rule.delay(session.profile.model.w.reshape(3, 8))


def branch(r, trace, role, session, model, follow):
    tape = np.array(r['tape'])
    params = np.array(r['params'])
    origin = params[111:114]
    session.begin()
    reset = joint.Session('instant')
    reset.begin()
    prior = lag(reset)
    events = []
    u = v = np.zeros(3)
    if r['start'] is None:
        return tape, events
    for j in range(r['start'], len(trace)):
        t = trace[j]
        q = body.measured(params, tape[:j])[-1, 1:4]
        encoder = STEP*np.floor(q/STEP+.5)
        if role == 'base':
            np.testing.assert_array_equal(encoder, t['encoder'])
        response = session.read(encoder)
        if role == 'reset':
            reset.read(encoder)
        step = np.zeros(3)
        if j < r['stop']:
            c, f = t['choice'], t.get('renewed')
            spec = pitch.prepare(t, response, model, follow)
            delta = pitch.advance(spec, u[None], v[None], 0.)[0]
            step = joint.safe(delta, u, origin)
            if role != 'base' and (f or c['period'] is not None):
                h = (f or c)['h']
                d = prior if role == 'prior' else lag(reset if role == 'reset' else session)
                if role == 'exchange':
                    d = d[[1, 0, 2]]
                room = 34+u+np.minimum(0, origin)
                corrected = joint.safe(rule.retain(step, v, room, h, d), u, origin)
                if np.any(step != corrected):
                    events.append(dict(index=j, h=h, d=d.tolist(), room=room.tolist(),
                                       before=step.tolist(), after=corrected.tolist()))
                step = corrected
            assert np.max(abs(step-v)) <= spec[-1]
        session.accept(step*STEP)
        if role == 'reset':
            reset.accept(step*STEP)
        u, v = u+step, step
        tape[j, 1:4] = origin+u
    assert np.max(abs(tape)) <= 34 and np.max(abs(tape[:, 1:4]-origin)) <= 34
    assert np.max(abs(np.diff(tape, axis=0))) <= 8
    return tape, events


def evaluate(reissue, r, z, session, model, follow):
    assert r['seed'] == z['seed']
    trace = z['trace'][16:]
    np.testing.assert_array_equal(np.array(r['tape'])*STEP, [t['issued'] for t in trace])
    np.testing.assert_allclose(joint.active.state(session.profile), z['local_body'], atol=1e-9, rtol=0)
    # Clone the original history at the start of each offer. Update the original last.
    branches = {k:branch(r, trace, k, session if k == 'base' else deepcopy(session), model, follow)
                for k in reversed(ROLES)}
    u = np.stack([branches[k][0] for k in ROLES])
    np.testing.assert_array_equal(u[0], r['tape'])
    settings = law.calibration(r['history'], .62, 2., 0.)
    h = reissue(r['params'], u, settings)
    np.testing.assert_allclose(h[0, h[0, :, 3] > 0], r['records'][r['history']]['impacts'],
                               atol=1e-8, rtol=0)
    np.testing.assert_array_equal(h[:, 0], np.broadcast_to(h[0, 0], h[:, 0].shape))
    n = contact.counts(h[None], r['deadline'])[0]
    timestamp = h[:, :, 3]
    valid = (timestamp > 0) & (timestamp < r['deadline'])
    assert n[0] == r['records'][r['history']]['hits'][0]
    data = {}
    for i, k in enumerate(ROLES):
        motion = None
        if r['start'] is not None:
            motion = contact.paired_lift.motion(np.asarray(r['params']), u[i], r['start'], r['stop'])
        diff = np.flatnonzero((u[i] != u[0]).any(axis=1))
        other = np.flatnonzero((u[i] != u[1]).any(axis=1))
        data[k] = dict(hits=int(n[i]), ordinary=int(valid[i].sum()), contacts=h[i, valid[i]][:4].tolist(),
                       motion=motion, events=branches[k][1],
                       first=int(diff[0]) if len(diff) else None, vs_carry=int(other.size))
    return dict(seed=r['seed'], group=r['group'], offer=r['offer'], deadline=r['deadline'],
                wait=r['start'] is None, **data)


def summary(rows, key):
    values = [r[key] for r in rows]
    n = np.array([v['hits'] for v in values])
    motions = [v['motion'] for v in values if v['motion']]
    movement = {}
    for kind in ('measured', 'issued'):
        data = [m[kind] for m in motions]
        movement[kind] = dict(rapid=sum(x['rapid'] for x in data),
                              turns=sum(x['reversals'] for x in data),
                              speed=float(np.mean([x['speed'] for x in data])),
                              jerk_per_speed=float(np.mean([x['jerk_per_speed'] for x in data])))
    return dict(hits=int(n.sum()), runs=n.tolist(), median=float(np.median(n)),
                reached=[int((n >= k).sum()) for k in (1, 2, 3, 4, 8)],
                first=n[::6].tolist(), groups=n.reshape(4, 6).sum(axis=1).tolist(),
                ordinary=sum(v['ordinary'] for v in values), waits=sum(r['wait'] for r in rows),
                gained=[r['seed'] for r in rows if r[key]['hits'] > r['base']['hits']],
                displaced=[r['seed'] for r in rows if r[key]['hits'] < r['base']['hits']],
                changes=sum(v['first'] is not None for v in values),
                different=sum(v['vs_carry'] > 0 for v in values), movement=movement,
                hold=float(np.mean([m['hold_deg'] for m in motions])))


def main():
    inputs = [ROOT/'PROTOCOL.md', Path(__file__), pitch.BASE, pitch.FOLLOW, joint.response.PRIOR,
              fork.CONTACT, fork.sim.CPP, *(Path(module.__file__) for module in
              (source, rule, joint, active, contact, body, fork, law, store, pitch, joint.active,
               joint.response, contact.paired_lift, body.motion))]
    model, follow = json.loads(pitch.BASE.read_bytes()), json.loads(pitch.FOLLOW.read_bytes())['w']
    datasets = []
    for g in range(4):
        path = source.ROOT/f'part-{g}.json.gz'
        records = json.loads(gzip.decompress(path.read_bytes()))
        assert store.pins([Path(k) for k in records['pins']]) == records['pins']
        inputs.append(path)
        datasets.append(records['rows'])
    panels = {}
    with law.runtime(fork) as reissue:
        for panel in source.PANELS:
            rows = []
            for g, dataset in enumerate(datasets):
                path = active.path(g, panel, 'zero')
                inputs.append(path)
                public = json.loads(gzip.decompress(path.read_bytes()))[:-1]
                batch = [r for r in dataset if r['player'] == 'zero' and r['history'] == panel]
                session = joint.Session('instant')
                for r, z in zip(batch, public, strict=True):
                    rows.append(evaluate(reissue, r, z, session, model, follow))
            stats = {k:summary(rows, k) for k in ROLES}
            panels[panel] = dict(rows=rows, stats=stats)
            print(panel, {k:(v['hits'], v['movement']['measured']['rapid']) for k, v in stats.items()},
                  body.cpu_time(), flush=True)
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(panels=panels, pins=store.pins(inputs), cpu=body.cpu_time()), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
