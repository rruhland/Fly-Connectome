"""CL1566. Isolate clock and code changes on the CL908 direct motor."""
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import motion_witness as model, optical_channels as channels
from . import optical_channels_native as native, signed_response_archive as archive
from .motion_witness import ROOT

LOCK = 'c93e88047f057f086520f26c2a315c99d1ebd394825f6c755eb8e6ad77babb29'


def optics(p, tick, key):
    a, b = [p['obs'][tick+k][1] for k in (0, model.K)]
    return model.features(a, None if b is None else b[:3], key)


def practice(job, files):
    fixed = model.Witness()
    ids = set()
    path = channels.ROOT/'trials.json.gz'
    files.add(path)
    prior = archive.read(path)
    assert all(archive.digest(k) == v for k, v in prior['pins'].items())
    for panel, source, slots in [('CL486', job.cuts, range(4)), ('CL488', job.test, range(2)),
                                 ('CL523', job.test, range(2, 4))]:
        cases = [c for slot in slots for c in source.cases(slot, files)]
        cases.sort(key=lambda c: tuple(c[0]['index'][:2]))
        for (_, p, tick, j, r, _), row in zip(cases, prior['groups'][panel]['rows'], strict=True):
            assert (p['card']['id'], j) == (row['id'], row['leg'])
            ids.add(row['id'])
            key = r['choice']['f']
            fixed.observe(optics(p, tick, key), key, row['later'])
    assert len(ids) == 72
    return fixed, ids


def commands(memory, bank, key, ref, limits, evidence, gain):
    plain = memory.read(bank, key, ref, limits)
    pairs = dict(rolling=[gain, gain], lookup=[1., gain], phase=[gain, 1.],
                 unit=[1., 1.], raw=[0., 0.])
    assert tuple(pairs) == model.ROLES
    result = []
    for lookup, phase in pairs.values():
        query = key + lookup * evidence
        seconds = key[2] + phase * evidence[2]
        if seconds <= 0. or query[2] <= 0. or (lookup == phase == 0.) or not np.any(evidence):
            result.append(plain)
            continue
        idx, w = memory.address(bank[0], query)
        u = memory.decode(w @ bank[1][idx], 60 * seconds, ref, limits)
        if lookup == phase:
            np.testing.assert_array_equal(u, memory.read(bank, query, ref, limits))
        u[model.K:2*model.K] += (u[:model.K] - plain[:model.K]).mean(0)
        u[:model.K] = plain[:model.K]
        result.append(np.clip(u, -.8, .8))
    return pairs, np.stack(result)


def prepare(cases, fixed, job, memory, bank, limits):
    rows, armed = [], []
    online, cold = deepcopy(fixed), model.Witness()
    history = channels.History()
    for s, p, tick, j, r, h in cases:
        uid = p['card']['id']
        rev = r['revision']
        key = np.array(r['choice']['f'])
        track = [v[1] for v in p['obs'][tick:r.get('recovery', len(p['obs']))]]
        delta, weight = job.cuts.revise.change(track[0], track[model.K])
        assert weight == rev['weight'] and delta.tolist() == rev['delta']
        evidence = weight * delta
        assert rev['gain'] == history.full()
        x = optics(p, tick, key)
        short = rev['length'] <= 4
        row = dict(game=int(s['index'][0]) % 24, id=uid, leg=j, gain=history.full(),
                   paid=p['placements']['delivered'][j]['near_landed'], short=short,
                   key=key.tolist(), features=None if x is None else x.tolist(),
                   delta=delta.tolist(), weight=weight)
        if short:
            predictions = {name: fit.predict(x) for name, fit in
                           [('online', online), ('cold', cold), ('fixed', fixed)]}
            choice = model.decisions(predictions, evidence, history.full())
            pairs, tapes = commands(memory, bank, key, np.array(h['ref']), limits, evidence, history.full())
            row.update(choice=choice, doses=pairs, n=online.n)
            armed.append((s, p, tick, j, r, row, tapes))
        sample = job.cuts.revise.cam.measurement(track)
        assert (sample is not None) == ('later' in rev)
        row['later'] = None
        if sample is not None:
            k, later = sample
            assert k > model.K and k == rev['learned_at'] and later.tolist() == rev['later']
            row['later'] = later.tolist()
            history.observe(evidence, later-key)
            for fit in (online, cold):
                fit.observe(x, key, later)
        rows.append(row)
    return rows, armed


def run():
    start = process_time()
    sys.setrecursionlimit(6500)
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    from . import braking_credit as job, stroke_states as states
    from . import intercept_memory_trials as direct
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t

    assert archive.digest(ROOT/'PROTOCOL.md') == LOCK
    files = {ROOT/'PROTOCOL.md', Path(__file__), long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in
                 (archive, model, channels, native, job, job.test, job.cuts, job.cuts.revise,
                  job.cuts.revise.cam, states, states.capture, direct, direct.memory,
                  direct.practice.fit, job.fork, job.engine, job.engine.native,
                  job.engine.native.advance, job.engine.access, job.engine.half_table,
                  t, t.A, long, long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E))
    bank, donors, _ = direct.training(files)
    fixed, past = practice(job, files)
    cases = [c for slot in range(4) for c in states.cases(slot, files)]
    cases.sort(key=lambda c: tuple(c[0]['index'][:2]))
    assert len(cases) == 320
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    groups = {}
    seen = set(past | donors)
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for i, panel in enumerate(('CL909', 'CL914')):
                current = [c for c in cases if int(c[0]['index'][0])//24 == i]
                ids = {p['card']['id'] for _, p, *_ in current}
                assert len(ids) == 24 and ids.isdisjoint(seen)
                seen.update(ids)
                rows, armed = prepare(current, fixed, job, direct.memory, bank, hand.limits)
                print(panel, len(rows), len(armed), process_time()-start, flush=True)
                groups[panel] = rows
                for case in armed:
                    native.trial(job, t, (long, sim, arena), hand, case)
    finally:
        arena.close()
        stock.close()
    pins = {str(p.resolve().relative_to(Path.cwd())): archive.digest(p) for p in files}
    data = dict(groups=groups, pins=pins, prior=dict(n=fixed.n, gram=fixed.gram.tolist(),
                cross=fixed.cross.tolist(), ids=sorted(past), donors=sorted(donors)),
                cpu=process_time()-start)
    raw = json.dumps(data, separators=(',', ':'), allow_nan=False).encode()
    with (ROOT/'trials.json.gz').open('xb') as f:
        f.write(gzip.compress(raw, mtime=0))
    print('CPU', data['cpu'])


if __name__ == '__main__':
    run()
