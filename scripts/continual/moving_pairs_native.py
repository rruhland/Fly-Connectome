"""CL1732. Native pairs for practice and direct transfer on held launches."""
import gzip
import json
import os
from pathlib import Path
import sys
from time import process_time_ns

import numpy as np

from . import moving_pairs as motor
from .moving_pairs_capture import ROOT, GAMES
from .strike_choice_score import TRIALS, LOCKS


def read(path):
    with gzip.open(path) as f:
        return json.load(f)


def cases(files, bank, hand, history, model):
    from . import first_states as states, split_pace_native as source
    games = read(GAMES)['games']
    ids = {p['card']['id'] for g in games for p in g['points']}
    with np.load(ROOT/'cuts.npz') as cuts:
        for k in np.argsort(cuts['index'][:, 0], kind='stable'):
            s = {name: cuts[name][k] for name in cuts.files}
            i, j, tick = map(int, s['index'])
            g = games[i]
            subset = games[:i]+games[i+1:]
            p, = g['points']
            mem, donors = model.pace.practice(bank, subset)
            assert len(donors) == 23 and p['card']['id'] not in donors
            budget = model.prior.learn(subset, hand.limits)[0]['learned']
            _, x, _, ref = p['obs'][tick]
            u = model.pace.intent(mem, np.asarray(x), 'full')
            yield 909, s, p, tick, j, g['requests'][j], ref[:5], u, budget, None
    budget = model.prior.learn(games, hand.limits)[0]['learned']
    assert budget.tolist() == history['budget']
    mem, _ = model.pace.practice(bank, games)
    for (panel, (s, p, tick, j, r, h)), prev in zip(source.cases(files, states), history['rows'], strict=True):
        assert p['card']['id'] == prev['id'] and prev['id'] not in ids
        assert prev['panel'] == panel and j == prev['leg']
        x = np.asarray(h['x'])
        u = model.pace.intent(mem, x, 'full')
        np.testing.assert_array_equal(u, prev['rates_pred'][3])
        code = model.pace.target.baseline(bank, np.array(r['choice']['f']))
        mem.append((x/model.pace.pace.vision.SCALE,
                    model.pace.pace.approach(code, 60*r['choice']['f'][2], r['tick']-tick)))
        if prev['fits']:
            yield panel, s, p, tick, j, r, h['ref'][:5], u, budget, prev


def main():
    from . import early_refit as model, late_meeting_drive as drive
    from . import braking_credit as job, intercept_memory_trials as direct
    from .late_meeting_capture import cpu, digest, pins
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    out = ROOT/'pairs.json.gz'
    assert not out.exists()
    capture = json.loads((ROOT/'capture.json').read_bytes())
    assert all(digest(k) == v for k, v in capture['pins'].items())
    assert digest(ROOT/'TRANSFER.md') == 'f1cc8252a6802693bf8b75fd94b0c3eee0eea3383b45b42b81c655b8d1d61d7e'
    assert digest(TRIALS) == LOCKS[TRIALS]
    history = read(TRIALS)
    files = {ROOT/'TRANSFER.md', ROOT/'capture.json', ROOT/'cuts.npz', TRIALS, Path(__file__),
             body.MODEL, job.engine.forecast.optics.gap.DATA, long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (motor, model, drive, model.prior, model.pace, model.pace.pace,
                 model.pace.target, model.meeting, job, job.fork, job.engine, direct, body, long, t))
    bank, excluded, _ = direct.training(files)
    arm, shift = body.Arm(), job.engine.load_shift()
    core = min(os.sched_getaffinity(0))
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    env = long, sim, arena
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for panel, s, p, tick, j, r, ref, u, budget, prev in cases(files, bank, hand, history, model):
                if cpu() > 65:
                    break
                lead = r['tick']-tick
                start = np.array(ref)
                f = np.array(r['choice']['f'])
                uid = p['card']['id']
                assert uid not in excluded and 0 < lead <= 26
                before, q, v = model.pace.pace.begin(u, lead, start, hand.limits)
                original = model.pace.commands(bank, f, start, hand.limits, r['revision'], lead, u, 'full')
                original = np.pad(original, ((0, 72-len(original)), (0, 0)))
                t0 = process_time_ns()
                info = model.pace.target.inputs(bank, arm, shift, f, start, hand.limits)
                gap = float(np.linalg.norm(info[-1][0]))
                tail, radius = motor.correct(f, q, v, start, info[0], budget, hand.limits, arm, shift)
                changed = np.vstack((before, tail[:72-lead]))
                ms = (process_time_ns()-t0)/1e6
                assert gap > .055 and np.array_equal(changed[:lead], original[:lead])
                batch = [original, changed]
                if prev is None:
                    search, details = model.refit(f, start, info[0], u, lead, budget, hand.limits, arm, shift)
                    assert np.array_equal(search[0, :lead], before)
                    wait = model.pace.commands(bank, f, start, hand.limits, r['revision'],
                                              lead, np.zeros(5), 'original')
                    n = min(len(wait), len(p['actions'])-tick, r.get('recovery', r['tick']+46)-tick)
                    np.testing.assert_array_equal(wait[:n], np.asarray(p['actions'][tick:tick+n])[:, :5])
                    batch.extend((search[0], np.pad(wait, ((0, 72-len(wait)), (0, 0)))))
                else:
                    assert gap == prev['radius']
                    np.testing.assert_array_equal(original, prev['rates'][3])
                batch = np.stack(batch)
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)
                result, measured, steps = drive.proof(job, env, cut, batch)
                legal = result['legal'].astype(bool).tolist()
                hit = (result['approach'][:, 18] == 1).tolist()
                assert np.all(measured[:(3 if prev is None else 2), :lead+1] == measured[:1, :lead+1])
                shifted = []
                if prev is None:
                    old = p['placements']['delivered'][j]
                    assert legal[3] == old['near_landed'] and hit[3] == (old['near_contact'] is not None)
                    teacher_gap = details[0]['radius']
                else:
                    assert legal[0] == prev['legal'][3] and hit[0] == prev['hit'][3]
                    np.testing.assert_array_equal(measured[0, :steps[0]], prev['q'][3])
                    teacher_gap = prev['fits'][3][0]['radius']
                    if legal[1]:
                        for dz in (-.001, .001):
                            changed_cut = t.A.shifted(arena, cut, dz)
                            challenge, _, _ = drive.proof(job, env, changed_cut, batch[1:2])
                            shifted.append(bool(challenge['legal'][0]))
                rows.append(dict(panel=panel, id=uid, leg=j, lead=lead, gap=gap, radius=radius,
                                 teacher_gap=teacher_gap, hit=hit, legal=legal, shifted=shifted,
                                 ms=ms, rates=batch.tolist(),
                                 q=[a[:k].tolist() for a, k in zip(measured, steps, strict=True)]))
                if len(rows) % 12 == 0:
                    print(panel, len(rows), round(cpu(), 2), flush=True)
    finally:
        arena.close()
        stock.close()
    data = dict(rows=rows, pins=pins(files), cpu=cpu())
    with out.open('xb') as f:
        f.write(gzip.compress(json.dumps(data, separators=(',', ':'), allow_nan=False).encode(),
                              mtime=0, compresslevel=3))
    print(len(rows), cpu(), flush=True)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
