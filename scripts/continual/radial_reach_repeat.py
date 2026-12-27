"""CL1879. Locked transfer to CL909 after discovering the radial correction."""
import os
from pathlib import Path
import sys

import numpy as np

from . import radial_reach as p, radial_reach_drive as drive
from .radial_reach_drive import cpu, digest, pins, read, study, HEIGHTS, DENSE

PLAN = p.ROOT/'REPEAT.md'
LOCK = '247804cdceac66cc08cbb2789daf7c9ae60abd19aa7fb47a0289336dd55d3f89'
OUT = p.ROOT/'repeat.json.gz'


def cases(files):
    from . import stroke_states as states, stroke_attribution as prior
    assert digest(PLAN) == LOCK
    saved = read(drive.OUT)
    assert all(digest(k) == v for k, v in saved['pins'].items())
    files.update((Path(__file__), PLAN, drive.OUT, *map(Path, saved['pins'])))
    records = [row for slot in range(4) for row in states.cases(slot, files)
               if int(row[0]['index'][0]) < 24 and row[3]]
    records.sort(key=lambda r: (int(r[0]['index'][0]), r[3]))
    bank, excluded, _ = prior.prior.training(files)
    assert all(r[1]['card']['id'] not in excluded for r in records)
    return records, bank, prior.replay


def decide(old, models, arm, shift, limits):
    base, ref = np.asarray(old['raw_tapes'][0]), np.asarray(old['origin'])
    for label, model in zip(('', 'raw_'), models, strict=True):
        _, old[label+'details'] = p.movements(
            model, np.asarray(old['forecast']), ref, limits, base,
            np.asarray(old[label+'pan']), arm, shift, old['length'] > 4)
        index, batch = drive.decision(base, old[label+'details'], ref, limits, not label)
        old[label+'index'] = index
        old[label+'tapes'] = batch.tolist()
    return [np.asarray(old[k+'tapes']) for k in ('', 'raw_')]


def grade(proof, old, models, arm, shift, limits, case):
    _, point, at, j, _, _ = case
    ref, base = np.asarray(old['origin']), np.asarray(old['raw_tapes'][0])
    batch = np.stack((p.grid.quantize(ref, limits, base), base))
    out, q, steps = proof(batch, 0.)
    receipt = point['placements']['delivered'][j]
    assert out['legal'][1] == receipt['near_landed']
    assert (out['approach'][1, 18] == 1) == (receipt['near_contact'] is not None)
    assert min(steps) > p.K
    np.testing.assert_allclose(q[1, :p.K+1], [v[2][:5] for v in point['obs'][at:at+p.K+1]],
                               rtol=0., atol=1.e-10)
    old.update(pan=q[0, :p.K+1, 0].tolist(), raw_pan=q[1, :p.K+1, 0].tolist(),
               raw_base=bool(out['legal'][1]))
    proposed = decide(old, models, arm, shift, limits)
    if len(proposed[0]) > 1:
        row = dict(old)
        checkpoint = dict(raw_pan=old['raw_pan'], q=[q[0, :steps[0]].tolist()], raw_base=old['raw_base'], wins=[])
        drive.evaluate(row, proposed, checkpoint, proof)
        assert row['wins'][0][0] == bool(out['legal'][0])
        return row
    old.update(steps=steps[:1], q=[q[0, :steps[0]].tolist()], wins=[], hits=[], raw_wins=[])
    for key in ('approach', 'exit', 'landing'):
        old[key] = [np.where(np.isfinite(out[key][0]), out[key][0], None).tolist()]
    for height in HEIGHTS[:3]:
        result = proof(batch[:1], height)[0] if height else out
        old['wins'].append([bool(result['legal'][0])])
        old['hits'].append([bool(result['approach'][0, 18] == 1)])
    return old


def run():
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import braking_credit as job, late_meeting_drive as replay
    assert not OUT.exists()
    assert os.sched_getaffinity(0) == {3} and os.environ['OMP_THREAD_LIMIT'] == '1'
    files = set()
    records, bank, decoder = cases(files)
    arm = body.Arm()
    with np.load(study.SHIFT) as z:
        shift = z['shift']
    models = [p.Travel(), p.Travel()]
    arena, hand, sim, stock, guard = job.engine.access.setup(t, 3, np.zeros(3))
    limits = hand.limits[:, :5]
    rows, checks, pilot = [], 0, None
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for case in records:
                if cpu() > 88.:
                    break
                s, point, at, j, req, h = case
                i = int(s['index'][0])
                ref = np.asarray(point['obs'][at][3][:5])
                np.testing.assert_array_equal(ref, h['ref'][:5])
                f = req['choice']['f']
                base = decoder(bank, np.asarray(f), ref, limits, req['revision'])
                n = len(study.window(point, at, req))
                np.testing.assert_array_equal(base[:n], np.asarray(point['actions'][at:at+n])[:, :5])
                old = dict(key=f'909-{i}', panel=909, i=i, j=j, at=at, length=req['revision']['length'],
                           origin=ref.tolist(), forecast=f, raw_tapes=[base.tolist()])
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)

                def proof(x, mm):
                    nonlocal checks
                    start = t.A.shifted(arena, cut, mm/1000.) if mm else cut
                    padded = np.pad(x, ((0, 0), (0, replay.model.HORIZON-46), (0, 0)))
                    checks += len(x)
                    return replay.proof(job, (long, sim, arena), start, padded)

                rows.append(grade(proof, old, models, arm, shift, limits, case))
                if len(rows) == 12:
                    pilot = dict(cases=len(rows), checks=checks, cpu=cpu())
                if len(rows) in (1, 12) or len(rows) % 50 == 0:
                    print(len(rows), checks, cpu(), flush=True)
    finally:
        arena.close()
        stock.close()
    study.archive.run.save(OUT, dict(rows=rows, pins=pins(files), limits=limits.tolist(),
                                    roster=len(records), pilot=pilot, heights=HEIGHTS, dense=DENSE,
                                    checks=checks, cpu=cpu()))
    print(len(rows), len(records), checks, cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
