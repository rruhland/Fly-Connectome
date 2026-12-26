"""CL1562. Native, shared-prefix component exchanges. Import the simulator only in run."""
import gzip
import json
import os
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import optical_channels as skill
from .optical_channels import ROOT
from .signed_response_archive import digest, read

LOCK = '0eac36ea6b19749034e0800e636c87821a2bc428884fa5d996a5c70dfafb38d3'


def prepare(job, train, source, slots, files, frozen):
    rows, lessons, armed = [], [], []
    history = skill.History()
    events = [row for slot in slots for row in source.cases(slot, files)]
    events.sort(key=lambda row: tuple(row[0]['index'][:2]))
    for s, p, tick, j, r, _ in events:
        game = int(s['index'][0])
        uid = p['card']['id']
        rev = r['revision']
        key = np.r_[r['choice']['f'], r['choice']['key']]
        stop = r.get('recovery', len(p['obs']))
        track = [v[1] for v in p['obs'][tick:stop]]
        delta, weight = job.cuts.revise.change(track[0], track[skill.K])
        assert weight == rev['weight'] and delta.tolist() == rev['delta']
        assert history.full() == rev['gain']
        original = job.cuts.command(train, p, tick, r)
        short = rev['length'] <= 4
        row = dict(game=game, id=uid, leg=j, short=short, gain=history.full(),
                   paid=p['placements']['delivered'][j]['near_landed'])
        if short:
            index, doses = history.gains(frozen)
            row.update(source=None if index is None else lessons[index], doses=doses,
                       key=key.tolist(), delta=delta.tolist(), weight=weight)
            tapes = commands(job, train, key, delta, weight, doses)
            np.testing.assert_array_equal(original, tapes[0])
            armed.append((s, p, tick, j, r, row, tapes))
        # A write cannot affect this decision. Preserve faults and missing labels.
        label = job.cuts.revise.cam.measurement(track)
        assert (label is not None) == ('later' in rev)
        row['later'] = None
        if label is not None:
            k, later = label
            assert k == rev['learned_at'] and k > skill.K and later.tolist() == rev['later']
            row['later'] = later.tolist()
            history.observe(weight * delta, later - key[:6])
            lessons.append(len(rows))
        rows.append(row)
    return rows, armed, history.full()


def commands(job, train, key, delta, weight, pairs):
    raw = skill.motor.recall(*train, key, 'small')
    tapes = []
    for lookup, phase in pairs.values():
        tape = skill.revise(train, key, raw, delta, weight, lookup, phase)
        if lookup == phase:
            expected = job.cuts.revise.revise(train, key, raw, delta, weight * lookup)
            np.testing.assert_array_equal(tape, expected)
        tapes.append(tape)
    return np.stack(tapes)


def trial(job, t, env, hand, case, example=False):
    s, p, tick, j, r, row, tapes = case
    assert not s['received'] and not s['latch']
    args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
    cut = env[0].P.cache._Cut(s['state'], False, args)
    actors = [lambda i, q, ref, tape=tape: tape[i] for tape in tapes]
    row['trials'] = []
    for dz in (0., -.001, .001):
        start = t.A.shifted(env[2], cut, dz) if dz else cut
        out, u, q, steps = job.fork.evaluate(*env, start, actors)
        assert min(steps) > skill.K
        assert (q[:, :skill.K+1] == q[:1, :skill.K+1]).all()
        assert (u[:, :skill.K] == u[:1, :skill.K]).all()
        for i, n in enumerate(steps):
            np.testing.assert_array_equal(u[i, :n], tapes[i, :n])
        hit = out['approach'][:, 18] == 1.
        side = job.engine.half_table.outcome(out['legal'], out['landing'])
        if not dz:
            if not example:
                job.engine.check(p, j, dict(side=int(side[0]), hit=bool(hit[0])))
            n = min(steps[0], r.get('recovery', tick+46)-tick, len(p['obs'])-tick)
            if example:
                n = min(n, r['revision']['center']['at'])
            assert n > skill.K
            np.testing.assert_array_equal(u[0, :n], np.array(p['actions'][tick:tick+n])[:, :5])
            np.testing.assert_allclose(q[0, :n], [v[2] for v in p['obs'][tick:tick+n]],
                                       atol=1.e-10, rtol=0.)
            row.update(rates=u.tolist(), q=q.tolist(), checked=n, steps=steps)
        row['trials'].append(dict(dz=dz, legal=out['legal'].astype(bool).tolist(), hit=hit.tolist(),
                                  side=side.tolist(), approach=out['approach'][:, 0].tolist()))


def exemplar(job, t, env, hand, train, files):
    from . import crossing_cause as old
    path = old.ROOT/'trials.json.gz'
    data = read(path)
    assert all(digest(k) == v for k, v in data['pins'].items())
    files.update([path, Path(old.__file__)])
    rec, = [x for x in data['rows'] if x['id'] == 5203 and x['leg'] == 7]
    s, p, tick, j, r, _ = next(v for v in old.cases(files)
                               if v[1]['card']['id'] == 5203 and v[3] == 7)
    low, high = rec['gains']
    key = np.r_[r['choice']['f'], r['choice']['key']]
    assert key.tolist() == rec['key'] and low == r['revision']['gain']
    delta, weight = job.cuts.revise.change(p['obs'][tick][1], p['obs'][tick+skill.K][1])
    pairs = dict(low=[low, low], phase=[low, high], lookup=[high, low], high=[high, high])
    tapes = commands(job, train, key, delta, weight, pairs)
    row = dict(id=5203, leg=7, doses=pairs, key=key.tolist(), delta=delta.tolist(),
               weight=weight, later=r['revision']['later'])
    trial(job, t, env, hand, (s, p, tick, j, r, row, tapes), example=True)
    for a, b in zip(rec['trials'], row['trials'], strict=True):
        assert a['legal'][::2] == b['legal'][::3] and a['hit'][::2] == b['hit'][::3]
    np.testing.assert_array_equal(row['rates'][::3], rec['trials'][0]['rates'][::2])
    return row


def run():
    start = process_time()
    sys.setrecursionlimit(6500)
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    from . import braking_credit as job, signed_response_archive as archive
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body

    assert digest(ROOT/'PROTOCOL.md') == LOCK and skill.K == job.cuts.revise.K
    np.testing.assert_array_equal(skill.SCALE, job.cuts.revise.SCALE)
    files = {ROOT/'PROTOCOL.md', Path(__file__), body.MODEL, long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (skill, skill.motor, archive, job, job.test, job.cuts,
                 job.cuts.revise, job.cuts.revise.cam, job.cuts.revise.flight, job.cuts.recorder,
                 job.worker, job.fork, job.engine, job.engine.native, job.engine.native.advance,
                 job.engine.access, job.engine.half_table, body, t, t.A, long, long.C, long.C.B,
                 long.C.L.F, long.P.cache, long.P.E))
    train = job.worker.training(files)
    groups, armed, ids = {}, [], set()
    frozen = None
    for panel, source, slots, count in [('CL486', job.cuts, range(4), 93),
                                         ('CL488', job.test, range(2), 122),
                                         ('CL523', job.test, range(2, 4), 66)]:
        rows, short, gain = prepare(job, train, source, slots, files, frozen)
        if frozen is None:
            frozen = gain
        roster = {r['id'] for r in rows}
        assert len(rows) == count and len(roster) == 24 and roster.isdisjoint(ids | {5203})
        ids.update(roster)
        groups[panel] = dict(rows=rows, final=gain)
        armed.extend(short)
        print(panel, len(short), gain, round(process_time()-start, 2), flush=True)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    env = long, sim, arena
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            example = exemplar(job, t, env, hand, train, files)
            print('5203', [v['legal'] for v in example['trials']], flush=True)
            for case in armed:
                trial(job, t, env, hand, case)
    finally:
        arena.close()
        stock.close()
    pins = {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}
    data = dict(groups=groups, example=example, pins=pins, cpu=process_time()-start)
    raw = json.dumps(data, separators=(',', ':'), allow_nan=False).encode()
    with (ROOT/'trials.json.gz').open('xb') as f:
        f.write(gzip.compress(raw, mtime=0))
    print('CPU', data['cpu'])


if __name__ == '__main__':
    run()
