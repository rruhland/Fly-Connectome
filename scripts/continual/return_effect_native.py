"""CL1846. Run native interventions while preserving each learner's own updates."""
from pathlib import Path
import os
import sys
import json

import numpy as np

from . import return_effect as policy, after_bounce_travel as source
from .after_bounce_travel import native, test, challenge, scoring, read, cpu, pins, digest
from .return_effect import ROOT, LEARNING, ROLES, tracking

PLAN = ROOT / 'PROTOCOL.md'
OUT = ROOT / 'trials.json.gz'
HEIGHTS = native.HEIGHTS


def public_cases(files):
    """Only optical packets, references and the recovered motor proposal are used at decision."""
    prior = read(source.OUT)
    assert all(digest(k) == h for k, h in prior['pins'].items())
    files.update({PLAN, Path(policy.__file__), Path(__file__), Path(source.__file__), source.OUT,
                  source.RESULT, test.TRIALS, challenge.OUT, *map(Path, prior['pins'])})
    filtered = {(r['group'], r['i'], r['j']): r for r in prior['rows']}
    games, first = native.inputs(files)
    public = []
    for group, path in (('main', test.TRIALS), ('other', challenge.OUT)):
        for index, r in enumerate(read(path)['rows']):
            i, j = r['i'], r['j']
            if group == 'main':
                state, p, at, req, offered = first[index]
                assert r['at'] == at and (state['i'], state['j']) == (i, j)
                ref = p['obs'][at][3][:5]
                early = policy.prior.early(req['choice']['f'], req['revision'])
                track = [v[1] for v in p['obs'][at:at+r['verified']]]
                panel = 1829
            else:
                ref, track, panel, early = r['ref'], r['track'], r['panel'], r['early']
            base = r['tapes'][0]
            old = filtered.get((group, i, j))
            if old is not None:
                assert old['tapes'][0] == base
                previous = old['tapes'][old['index']['filter']]
            else:
                assert r['index']['fresh'] == 0
                previous = base
            public.append(dict(panel=panel, i=i % 24, j=j, ref=ref, forecast=list(early), track=track,
                               base=base, previous=previous, earlier=r))
    assert len(public) == 408
    return games, first, public


def choices(record, history, limits, arm, shift):
    i, j, panel = (record[k] for k in ('i', 'j', 'panel'))
    if j == 1:
        history.start()
    sample = policy.observe(record['track'])
    deadline = min(45, max(9, round(60.*record['forecast'][2])))
    base, ref = np.array(record['base']), np.array(record['ref'])
    actions, details = policy.plan(arm, shift, limits, ref, base, sample, history, deadline)
    actions.update(ordinary=base, previous=np.asarray(record['previous']))
    tapes, index = [], {}
    for role in ROLES:
        tape = actions[role]
        assert tape.shape == (46, 5) and np.max(abs(tape)) <= .8
        idx = next((k for k, t in enumerate(tapes) if np.array_equal(tape, t)), None)
        if idx is None:
            idx = len(tapes)
            tapes.append(tape)
        index[role] = idx
    k, f = (None, None) if sample is None else (sample[0], sample[1].tolist())
    row = dict(panel=panel, i=i, j=j, k=k, f=f, deadline=deadline, details=details, index=index,
               updates={r: m.n for r, m in history.models.items()})
    return row, np.stack(tapes)


def update(history, row, record, limits):
    """Take the historical requested deadline or the last available observation if earlier."""
    for role in LEARNING:
        u = row['index'][role]
        q = np.asarray(row['q'][u])[:row['deadline']+1]
        refs = tracking.references(np.array(record['ref']), np.asarray(row['tapes'][u])[:len(q)-1], limits)
        history.observe(role, q, refs)


def cases(files, first):
    from . import stroke_states as states, swing_states as swing, packet_duel_native as old
    extra = [(panel, i, item) for panel, i, item in old.cases(states, swing, files)
             if panel != 909 and item[3]]
    extra.sort(key=lambda x: (x[0], x[1], x[2][3]))
    return first+[(s, p, at, req, p['placements']['delivered'][j])
                  for _, _, (s, p, at, j, req, h) in extra]


def grade(row, record, tapes, t, job, replay, env, hand, case):
    s, p, at, req, outcome = case
    prev = record['earlier']
    assert (row['j'], at) == (outcome['leg'], prev['at'])
    assert tuple(record['ref']) == tuple(p['obs'][at][3][:5])
    row.update(verified=prev['verified'], at=at, bounce=outcome['near_bounce']['step']-at)
    if len(tapes) == 1:
        assert np.array_equal(tapes[0], prev['tapes'][0])
        for key in ('q', 'steps', 'approach', 'exit', 'tapes'):
            row[key] = prev[key][:1]
        row['measured'] = prev['measured']
        for key in ('hits', 'wins'):
            row[key] = [v[:1] for v in prev[key][:3]]
        return
    # Record the earliest change for evaluator prefix verification. The original
    # comparator has a different trigger on some arrivals.
    trigger = row['k']
    first = int(np.flatnonzero((tapes != tapes[:1]).any(axis=(0, 2)))[0])
    row['k'] = first
    args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
    cut = env[0].P.cache._Cut(s['state'], False, args)
    native.evaluate(t, job, replay, env, cut, tapes, row, case)
    row['k'] = trigger
    np.testing.assert_array_equal(prev['q'][0], row['q'][0])
    for a, b in zip(prev['wins'], row['wins']):
        assert a[0] == b[0]


def run():
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import braking_credit as job, late_meeting_drive as replay

    assert not OUT.exists()
    files = {Path(m.__file__) for m in (job, replay, native, body, t, long, policy.prior, tracking)}
    games, first, records = public_cases(files)
    physical = cases(files, first)
    arm, shift = body.Arm(), job.engine.load_shift()
    practice = tracking.practice(games)
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    limits = hand.limits[:, :5]
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for record, case in zip(records, physical, strict=True):
                if not rows or rows[-1]['panel'] != record['panel']:
                    history = policy.BodyHistory(practice)
                if cpu() > 540.:
                    break
                row, tapes = choices(record, history, limits, arm, shift)
                grade(row, record, tapes, t, job, replay, (long, sim, arena), hand, case)
                update(history, row, record, limits)
                rows.append(row)
                if len(rows) in (1, 180, 293, 408) or len(rows) % 40 == 0:
                    print(len(rows), round(cpu(), 2),
                          [sum(r['wins'][0][r['index'][name]] for r in rows) for name in ROLES],
                          flush=True)
    finally:
        arena.close()
        stock.close()
    native.study.save(OUT, dict(rows=rows, roles=ROLES, limits=limits.tolist(), pins=pins(files),
                               heights=HEIGHTS, cpu=cpu()))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
