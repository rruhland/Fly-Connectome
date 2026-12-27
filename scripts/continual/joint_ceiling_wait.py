"""CL1789. Matched removal of preparation with and without the cue blend."""
import gzip
import json
import os
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import joint_ceiling_audit as audit
from .joint_ceiling_audit import ROOT, study, native, score, check, trial
from .joint_ceiling import intent, movement

OUT = ROOT/'waiting.json.gz'
LOCKS = {
    ROOT/'PREPARATION.md': '9cffceba0f77412e7f87f0e3319b2d7283f4bfcffbbd1236aa5873738863589f',
    audit.OUT: '3c54da4b33f0cc72316e2959174e0e246cf38bc9fbd33506cba455abfddd3235',
    study.PARTS['early']: 'ed0c5f3b5400b28c0bdc3acfce57c66d6d91769196c04075ad2aa454ac63e26e',
}


def paired(before, initial, clock, later):
    flex = np.array([.8, .8, .8, .4, .8])
    raw = initial if later is None else later[0]
    changed = movement(before, initial, clock, flex, later)
    baseline = native.pad(before, raw)
    candidate = native.pad(before, changed[len(before):])
    assert np.array_equal(candidate[:, [0, 1, 2, 4]], baseline[:, [0, 1, 2, 4]])
    return baseline, candidate


def tapes(bank, r, limits):
    from . import intercept_memory as motor
    ref, f = np.array(r['ref']), np.array(r['f'])
    wait = intent(bank, r['lead'], np.zeros(5), ref, f, r['revision'], limits)
    cue = np.zeros_like(wait[0]), motor.read(bank, f, ref, limits), wait[2], None
    return np.stack([*paired(*wait), *paired(*cue)])


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    assert all(native.digest(p) == h for p, h in LOCKS.items())
    data = score.read(study.PARTS['early'])
    assert all(native.digest(p) == h for p, h in data['pins'].items())
    files = {*LOCKS, Path(__file__), Path(audit.__file__), *map(Path, data['pins'])}
    from . import split_pace_native as source, first_states as states, late_meeting_drive as drive
    from . import braking_credit as job, intercept_memory_trials as direct
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t

    bank, excluded, _ = direct.training(files)
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for panel, case, old in trial.led(source, states, files):
                if process_time() > 162:
                    break
                s, point, tick, leg, request, obs = case
                assert point['card']['id'] == old['id'] and old['id'] not in excluded
                assert not s['received'] and not s['latch'] and request['tick']-tick == old['lead']
                assert request['choice']['f'] == old['f'] and request['revision'] == old['revision']
                batch = tapes(bank, old, hand.limits)
                cut = long.P.cache._Cut(s['state'], False,
                    (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0]))
                results = native.grade(job, (long, sim, arena), t, drive, cut, batch, True)
                baseline = results[0]
                n = old['steps'][1]
                np.testing.assert_array_equal(batch[0, :n], old['rates'][1][:n])
                assert baseline['q'] == old['q'][1][:n] and baseline['hit'] == old['hit'][1]
                assert baseline['legal'] == old['wins'][0][1]
                if baseline['legal']:
                    assert baseline['shifts'] == [w[1] for w in old['wins'][1:]]
                rows.append(dict(panel=panel, id=old['id'], leg=leg, outcomes=results,
                                 commands=list(map(native.digest_array, batch))))
                if len(rows) in (1, 228) or not len(rows) % 50:
                    print(len(rows), round(process_time(), 2),
                          np.sum([[a['legal'] for a in r['outcomes']] for r in rows], axis=0), flush=True)
    finally:
        arena.close()
        stock.close()
    pins = {str(p.resolve().relative_to(Path.cwd())): native.digest(p) for p in sorted(files)}
    data = dict(rows=rows, limits=hand.limits.tolist(), pins=pins, cpu=process_time())
    with OUT.open('xb') as stream:
        raw = json.dumps(data, separators=(',', ':'), allow_nan=False).encode()
        stream.write(gzip.compress(raw, mtime=0, compresslevel=4))
    print(len(rows), process_time(), flush=True)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
