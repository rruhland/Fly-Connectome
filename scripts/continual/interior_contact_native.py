"""CL1905. Advance the native arm through recovery before the same incoming cut."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import sys

import numpy as np

from . import interior_contact as fit, interior_contact_capture as capture
from .interior_contact_capture import ROOT, read, digest, pins, cpu, study, source

PLAN = ROOT/'SOLVER.md'
LOCK = '647b238b4bc89986f5048bc2fad9ddc14fd1ef14a719efc68d7e0b0d6c56c230'
OUT = ROOT/'trials.json.gz'
HEIGHTS = (0., -1., 1.)


def inputs(files):
    assert digest(PLAN) == LOCK
    prior = json.loads(capture.REPORT.read_bytes())
    assert all(digest(k) == v for k, v in prior['pins'].items())
    files.update((PLAN, Path(__file__), Path(fit.__file__), capture.REPORT, *map(Path, prior['pins'])))
    with np.load(capture.CUTS) as f:
        states = {(int(v[0]), int(v[1])): dict(zip(f.files, v)) for v in zip(*map(f.get, f.files))}
    cases = []
    for i, p, group in capture.examples(files):
        for start, (j, at, s, grade) in group.items():
            early = states[i, j]
            assert early['start'] == start and early['at'] == at
            cases.append((i, j, start, at, early, dict(s, received=False, latch=False), p, grade))
    return sorted(cases, key=lambda case: case[-1]['near_landed'])


def finite(a):
    return np.where(np.isfinite(a), a, None).tolist()


def grade(out, q, steps):
    app, leave = out['approach'][0], out['exit'][0]
    return dict(win=bool(out['legal'][0]), hit=bool(app[18]),
                radius=float(leave[8]) if leave[1] == 1 else None, approach=finite(app),
                exit=finite(leave), landing=finite(out['landing'][0]), steps=int(steps[0]))


@contextmanager
def court(files):
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body, tt29_partner_fast as native
    from . import recovery_clock as clock, body_start, braking_credit as job, late_meeting_drive as replay
    assert os.sched_getaffinity(0) == {2}
    teacher = clock.teacher
    cap_file = teacher.job.effect_practice.flight.ROOT/'results.json'
    files.update((body.MODEL, cap_file, Path(native.__file__).with_suffix('.cpp'),
                  job.engine.forecast.optics.gap.DATA, long.C.L.F.CPP))
    files.update(Path(m.__file__) for m in (teacher, teacher.clearance, teacher.pace, body, native,
                                            job, clock, body_start, replay, job.fork, t, t.A, long))
    arm, shift = body.Arm(), job.engine.load_shift()
    cap = np.array(json.loads(cap_file.read_bytes())['cap'])
    a, hand, sim, stock, guard = job.engine.access.setup(t, 2, np.zeros(3))
    limits = hand.limits[:, :5]
    flight = native.NativeBallFlight(a)
    checks = []

    def deliver(early, s, tape, lead, heights=HEIGHTS):
        assert len(tape) == 46+lead and abs(tape).max() <= .8
        state, reason, trace = s, None, []
        if lead:
            state, reason, trace = clock.progress(a, hand, long, guard, early, s, tape[:lead])
        rec = dict(reason=reason, grades=[], history=np.array(trace).tolist(), tape=tape.tolist())
        if reason:
            return rec
        cut = body_start.restore(state, a, hand, long)
        batch = np.pad(tape[None, lead:], ((0, 0), (0, replay.model.HORIZON-46), (0, 0)))
        for mm in heights:
            chosen = t.A.shifted(a, cut, mm/1000.) if mm else cut
            out, q, steps = replay.proof(job, (long, sim, a), chosen, batch)
            rec['grades'].append(grade(out, q, steps))
            checks.append(1)
            if mm == 0.:
                rec['q'] = q[0, :steps[0]].tolist()
        return rec

    def solve(s, early, lead):
        body_start.restore(s, a, hand, long)
        path = flight.path(a.ball, a.velocity, a.spin, 1, bounced=False, horizon=1.4)
        target = fit.targets(path)
        for mode, lag, state in (('early', lead, early), ('cue', 0, s)):
            ref = state['ref'][:5]
            for info in fit.proposals(teacher, arm, shift, target, ref, cap, limits, lag):
                tape = teacher.tapes(np.array([info['code']]), lag, ref, limits)[0]
                yield mode+'_'+info['family'], info, tape

    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a):
            yield limits, deliver, solve, checks
    finally:
        a.close()
        stock.close()


def task(case, deliver, solve):
    i, j, start, at, early, s, p, outcome = case
    lead = at-start
    prior = np.array(p['actions'][start:at])[:, :5]
    original = deliver(early, s, np.vstack([prior, s['proposal']]), lead)
    assert not original['reason'], original['reason']
    error = np.max(np.abs(np.subtract(original['history'], [obs[2] for obs in p['obs'][start:at+1]])))
    assert error < 1.e-7
    g = original['grades'][0]
    assert g['win'] == outcome['near_landed'] and g['hit'] == (outcome['near_contact'] is not None)
    groups = {k: [] for k in fit.GROUPS}
    for k, info, tape in solve(s, early, lead):
        trial = deliver(early, s, tape, info['lead'])
        groups[k].append(dict(info=info, **trial))
    return dict(i=i, j=j, start=start, at=at, baseline=original, error=float(error), groups=groups)


def run():
    assert not OUT.exists()
    files, rows = set(), []
    cases = inputs(files)
    with court(files) as (limits, deliver, solve, checks):
        for case in cases:
            row = task(case, deliver, solve)
            rows.append(row)
            results = [[sum(fit.stable(e) for e in group),
                        sum(not e['reason'] and e['grades'][0]['win'] for e in group),
                        sum(bool(e['reason']) for e in group)] for group in row['groups'].values()]
            print(*case[:2], results, cpu(), flush=True)
            if cpu() > 260.:
                break
    study.save(OUT, dict(rows=rows, limits=limits.tolist(), checks=len(checks),
                         heights=HEIGHTS, pins=pins(files), cpu=cpu()))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
