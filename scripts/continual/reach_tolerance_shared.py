"""CL1920. Share each common public history through the first inward observation."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import reach_tolerance_panel as test
from .reach_tolerance_panel import ROOT, observe, step, Snapshot, cpu, pins, digest, study

PLAN = ROOT/'SHARING.md'
LOCK = 'a6d374b22f4d06a2ce8e4557f3a03778be9c6d486247464c2218afcf461125a4'


def common(case, a, res, env, build, saved):
    _, _, start, _, _, _, point, _ = case
    camera, _, *limits = res
    begin, sensor, ref, receipt = saved.restore(a)
    obs, actions = [], []
    for k in range(begin, start+200):
        sample = observe(a, sensor, camera, k, ref, receipt)
        if k <= start:
            assert sample == point['obs'][k]
        if k < start:
            u = np.array(point['actions'][k])
        else:
            if k == start:
                player = build(ref, sample[1], 'unchanged')
            if test.policy.side(sample[1]):
                return Snapshot(a, sensor, k, ref, receipt), obs, actions, sample
            obs.append(sample)
            rate = player.command(sample[1], np.asarray(sample[2]), ref[:5])
            actions.append(rate.tolist())
            u = np.r_[rate, 0.]
        ref, receipt, done = step(a, env, ref, limits, u)
        if done:
            return None, obs, actions, None
    raise ValueError('no inbound read or fault')


def finish(case, a, res, env, build, split, role, crop):
    saved, prior, rates, initial = split
    _, _, start, at = case[:4]
    camera, _, *limits = res
    player = build(np.asarray(prior[0][3]), prior[0][1], role)
    for (_, x, q, ref), u in zip(prior, rates, strict=True):
        assert np.array_equal(player.command(x, np.asarray(q), np.asarray(ref)), u)
    obs, actions = list(prior), list(rates)
    receipt = False
    stop = None
    if saved is not None:
        begin, sensor, ref, receipt = saved.restore(a)
        for k in range(begin, start+200):
            if k == begin:
                sample = initial
            elif stop is not None and k >= stop:
                sample = [receipt, None, a.joints[:5].tolist(), ref[:5].tolist()]
            else:
                sample = observe(a, sensor, camera, k, ref, receipt)
            obs.append(sample)
            rate = player.command(sample[1], np.asarray(sample[2]), ref[:5])
            if crop and k == begin:
                p = player.servo.practice[player.choice.branch]
                last = max(j for j, f in enumerate(p.forecast) if f is not None)
                stop = max(begin+1, start+last+1)
            actions.append(rate.tolist())
            ref, receipt, done = step(a, env, ref, limits, np.r_[rate, 0.])
            if done or (receipt and k >= at):
                break
        else:
            raise ValueError('unresolved exchange')
    return dict(mode=role, award=receipt, obs=obs, actions=actions, branch=player.choice.branch,
                read=player.choice.read, dx=player.dx, first=player.first, stop=stop,
                events=[e for e in a.events if e['step'] >= start])


def panel(case, a, res, env, roi, far, ready, build, held, files):
    i, j, start = case[:3]
    path = ROOT/f'panel_{i}.json.gz'
    assert not path.exists() and digest(PLAN) == LOCK
    files.update((Path(__file__), PLAN))
    before = cpu()
    saved = test.prefix(case, a, res, env, roi, ready)
    rows = []
    for mm in (0, 20)+test.CHANGES:
        for alt in (False, True):
            draw = test.capture.alternate(far.Q.S.draw, j) if alt else far.Q.S.draw
            requests = []
            trials = {}
            with patch.object(far.Q.S, 'draw', test.change(draw, j, mm, requests)):
                split = common(case, a, res, env, build, saved)
                for role in test.ROLES:
                    r = finish(case, a, res, env, build, split, role, mm in test.CHANGES)
                    if role == 'unchanged' and mm not in test.CHANGES:
                        previous = held[i, alt, mm]
                        for field in ('obs', 'actions', 'events', 'award'):
                            assert previous[field] == json.loads(json.dumps(r[field])), (i, alt, mm, field)
                    trials[role] = r
                    if not mm:
                        break
            assert len(requests) == 1
            rows.append(dict(i=i, j=j, start=start, mm=mm, alt=alt, request=requests[0], trials=trials))
            print(i, mm, int(alt), [int(r['award']) for r in trials.values()], round(cpu(), 2), flush=True)
    study.save(path, dict(rows=rows, pins=pins(files), cpu=cpu()-before, total=cpu()))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    with patch.object(test, 'panel', panel):
        test.run([int(x) for x in sys.argv[1:]] or [8, 2])
