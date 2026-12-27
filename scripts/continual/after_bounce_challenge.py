"""CL1837. Reissue the same feedback on two other direct-player histories."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import after_bounce_innovation as test
from .after_bounce_innovation import native, scoring, policy, ROOT, read, pins, cpu, digest

PLAN = ROOT / 'CHALLENGE.md'
OUT = ROOT / 'challenge.json.gz'
RESULTS = ROOT / 'challenge.json'
ROLES = ('base', 'early', 'reverse', 'delayed', 'fresh', 'stalled')


def decide(arm, shift, limits, weights, ref, tape, early, track):
    pair = policy.sight(track)
    renewal = test.renewal(track)
    proposals = []
    info = dict(k=None, renewal=None, index=dict.fromkeys(ROLES, 0), details={})
    if pair is not None:
        k = pair[0]
        info['k'] = k
        proposals.extend([('early', early, k), ('reverse', early, k)])
    if renewal is not None:
        at, old, new, stale, _ = renewal
        assert old == info['k'] and at > old
        info['renewal'] = at
        proposals.extend([('delayed', early, at), ('fresh', new, at), ('stalled', stale, at)])
    tapes = [tape]
    refs = policy.tracking.references(ref, tape, limits)
    measured = policy.tracking.prediction(refs, weights)
    for role, f, k in proposals:
        corrected, detail = policy.feedback(arm, shift, tape, limits, refs, measured, f, k, role == 'reverse')
        info['details'][role] = detail
        if detail['changed']:
            assert np.array_equal(corrected[:k], tape[:k]) and np.max(abs(corrected)) <= .8
            info['index'][role] = len(tapes)
            tapes.append(corrected)
    return info, np.stack(tapes)


def run():
    from . import stroke_states as states, swing_states as swing, packet_duel_native as old
    from . import braking_credit as job, late_meeting_drive as replay, stroke_attribution as original
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    assert not OUT.exists()
    modules = (test, native, policy, states, swing, old, original, original.prior, original.memory,
               states.capture, body, job, job.fork, job.engine, job.engine.native, job.engine.native.advance,
               job.engine.access, replay, replay.model, long, long.P.cache, long.C, long.C.B,
               long.C.L.F, long.P.E, t, t.A)
    files = {PLAN, Path(__file__), test.RESULTS, scoring.RESULT, long.C.L.F.CPP,
             body.MODEL, scoring.SHIFT, *[Path(m.__file__) for m in modules]}
    practice, prior = native.inputs(files)
    exclude = {p['card']['id'] for g in practice for p in g['points']}
    exclude.update(item[1]['card']['id'] for item in prior)
    bank, used, _ = original.prior.training(files)
    weights = policy.tracking.practice(practice).weights()
    shift, arm = job.engine.load_shift(), body.Arm()
    cases = [(panel, i, case) for panel, i, case in old.cases(states, swing, files)
             if panel != 909 and case[3]]
    cases.sort(key=lambda r: (r[0], r[1], r[2][3]))
    assert len(cases) == 228
    ids = {panel: {case[1]['card']['id'] for code, i, case in cases if code == panel}
           for panel in (914, 1102)}
    assert ids[914].isdisjoint(ids[1102])
    assert (ids[914] | ids[1102]).isdisjoint(exclude | used)
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    limits = hand.limits[:, :5]
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for panel, i, (s, p, tick, j, r, h) in cases:
                assert not s['received'] and not s['latch']
                rev = r['revision']
                ref = np.asarray(h['ref'][:5])
                f = np.array(r['choice']['f'])
                tape = original.replay(bank, f, ref, limits, rev)
                n = min(len(tape), len(p['actions'])-tick, r.get('recovery', tick+46)-tick)
                np.testing.assert_array_equal(tape[:n], np.asarray(p['actions'][tick:tick+n])[:, :5])
                track = [x[1] for x in p['obs'][tick:tick+n]]
                row, tapes = decide(arm, shift, limits, weights, ref, tape, policy.early(f, rev), track)
                row.update(i=i+(24 if panel == 1102 else 0), panel=panel, j=j, case=p['card']['id'],
                           verified=n, ref=ref.tolist(), at=tick, track=track, early=policy.early(f, rev).tolist(),
                           label=rev.get('later'), learned_at=rev.get('learned_at'))
                if row['renewal'] is not None and 'learned_at' in rev:
                    assert row['renewal'] < rev['learned_at']
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)
                item = s, p, tick, r, p['placements']['delivered'][j]
                native.evaluate(t, job, replay, (long, sim, arena), cut, tapes, row, item)
                rows.append(row)
                if len(rows) % 30 == 0:
                    print(len(rows), round(cpu(), 2), flush=True)
                if cpu() > 245.:
                    break
    finally:
        arena.close()
        stock.close()
    native.study.save(OUT, dict(rows=rows, weights=weights.tolist(), limits=limits.tolist(),
                               pins=pins(files), roles=ROLES, cpu=cpu()))


def summarize(rows):
    eligible = [r for r in rows if r['renewal'] is not None and r['label'] is not None]
    changed = [r for r in rows if len(r['tapes']) > 1]
    stats = {}
    for role in ROLES:
        win, hit = (scoring.awards(rows, k, role) for k in ('wins', 'hits'))
        st = stats[role] = dict(legal=int(win[:, 0].sum()), contacts=int(hit[:, 0].sum()),
            stable=int(win.min(1).sum()), heights=win.sum(0).tolist(), control=scoring.contrast(rows, role),
            first6=int(win[[r['i'] % 24 < 6 for r in rows], 0].sum()),
            changes=sum(r['index'][role] > 0 for r in rows), motion=scoring.movement(changed, role))
        if role in ('fresh', 'stalled', 'delayed'):
            err = np.abs([np.subtract(r['details'][role]['f'], r['label']) for r in eligible])
            st.update(mae=err.mean(0).tolist(), below=int(sum(r['details'][role]['f'][1] < .78
                                                              for r in eligible)))
    return dict(stats=stats, eligible=len(eligible), changed=len(changed), n=len(rows),
                reissued=sum(len(r['tapes'])*len(r['wins']) for r in rows))


def score():
    from scripts.experimental import tt1065_rotary_transfer as body
    d = read(OUT)
    assert all(digest(k) == v for k, v in d['pins'].items())
    files = {OUT, Path(__file__), Path(scoring.__file__), *map(Path, d['pins'])}
    with np.load(scoring.SHIFT) as z:
        shift = z['shift']
    weights = policy.tracking.practice(read(native.source.PRACTICE)['games']).weights()
    np.testing.assert_array_equal(weights, d['weights'])
    rows = d['rows']
    arm = body.Arm()
    for r in rows:
        info, tapes = decide(arm, shift, np.asarray(d['limits']), weights, np.array(r['ref']),
                             np.array(r['tapes'][0]), np.array(r['early']), r['track'])
        assert info == {k: r[k] for k in info}
        np.testing.assert_array_equal(tapes, r['tapes'])
        assert not np.any(np.array(r['wins']) & ~np.array(r['hits']))
    group = {str(k): summarize([r for r in rows if r['panel'] == k]) for k in (914, 1102)}
    out = summarize(rows)
    base, lead, reverse, _, fresh, stalled = (out['stats'][k] for k in ROLES)
    gates = dict(coverage=len(rows) == 228, no_losses=not lead['control']['losses'],
                 stable=lead['stable'] >= base['stable'], reverse=lead['legal'] > reverse['legal'],
                 both=all(p['stats']['early']['control']['gains'] for p in group.values()))
    for k in ('rapid_rate', 'jerk'):
        gates[k] = lead['motion']['measured'][k] <= base['motion']['measured'][k]
    out.update(groups=group, gates=gates, advance=all(gates.values()), active_cpu=d['cpu'],
               renewal=(fresh['mae'][1] < stalled['mae'][1] and
                        fresh['control']['losses'] < stalled['control']['losses']),
               pins=pins(files), cpu=cpu())
    with RESULTS.open('x') as f:
        json.dump(out, f, allow_nan=False, indent=2)
        f.write('\n')
    print(gates, cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    {'run': run, 'score': score}[sys.argv[1]]()
