"""CL1888. Reissue commands, replay chosen awards, and score the fixed offers."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import rally_experience as policy
from .rally_experience import TRIALS, REPORT, STATES, ROLES
from .rally_reuse_screen import digest, pins, read
from .rally_reuse_score import motion


def verify(data):
    """Reconstruct every menu from the recorded cue and reference."""
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import rally_reuse_screen as archive

    assert digest(policy.PLAN) == policy.LOCK
    assert all(digest(f) == h for f, h in data['pins'].items())
    arm, bank = body.Arm(), archive.bank()
    with np.load(policy.SHIFT) as z:
        shift = z['shift']
    limits = np.array(data['limits'])
    checks, ids = 0, []
    for r in data['rows']:
        panel, game, leg = r['panel'], r['game'], r['leg']
        ids.append((panel, game, leg))
        f, ref = np.array(r['cue']), np.array(r['ref'])
        if panel == 909:
            specs = [(j*.05, 0) for j in range(-2, 3)]
        else:
            bias = (.060 if panel == 914 else -.040)*(1 if game < 8 or game >= 16 else -1)
            assert bias == r['bias']
            specs = [(dx, k) for dx in (bias, 0.) for k in range(3)]
        shape = (1 if panel == 909 else 3, len(specs))
        assert np.shape(r['wins']) == np.shape(r['hits']) == shape
        assert not np.any(np.asarray(r['wins']) & ~np.asarray(r['hits']))
        assert len(r['tapes']) == len(r['q']) == len(specs)
        assert [len(a) for a in r['q']] == r['steps']
        checks += 1+shape[0]*shape[1]
        for i, (dx, k) in enumerate(specs):
            cue = policy.translate(f, dx)
            query = policy.translate(cue, -STATES[k])
            actions = policy.motor.read((*bank, None), query, ref, limits)
            tape = policy.rounding.quantize(ref, limits, actions)
            np.testing.assert_array_equal(tape, r['tapes'][i])
            counts = (ref+np.cumsum(tape*limits[0], axis=0))/policy.rounding.PERIOD
            np.testing.assert_allclose(counts, np.rint(counts), atol=1.e-9, rtol=0.)
            idx, w = policy.motor.address(bank[0], query)
            g = policy.radii(arm, shift, ref, f if panel == 909 else cue, w @ bank[1][idx])
            np.testing.assert_array_equal(g, r['distances'][i])
    assert ids == sorted(set(ids)) and checks == data['checks']


def paired(rows, history, comparison):
    gains, losses, changed = [], [], 0
    delta = [0]*24
    for r, a, b in zip(rows, history, comparison, strict=True):
        if a['index'] != b['index']:
            changed += int(r['tapes'][a['index']] != r['tapes'][b['index']])
        if a['legal'] != b['legal']:
            key = f"{r['game']}/{r['leg']}"
            (gains if a['legal'] else losses).append(key)
            delta[r['game']] += 1 if a['legal'] else -1
    return dict(changed=changed, gains=gains, displaced=losses, net=sum(delta),
                omit_best=sum(delta)-max(0, max(delta)), games=delta)


def movement(rows, history):
    points = []
    for r, a in zip(rows, history, strict=True):
        i, n = a['index'], min(46, min(r['steps']))
        assert n >= 4
        points.append(dict(actions=r['tapes'][i][:n-1],
                           obs=[[None, None, q] for q in r['q'][i][:n]]))
    return motion([dict(points=points)])


def scores(rows, history, target, fixed):
    w = np.array([[y[a['index']] for y in r['wins']]
                  for r, a in zip(rows, history, strict=True)])
    hits = sum(r['hits'][0][a['index']] for r, a in zip(rows, history, strict=True))
    use = np.array([a['k'] for a in history])
    exact = use == np.array([b['k'] for b in target])
    leg = np.array([r['leg'] for r in rows])
    game = np.array([r['game'] for r in rows])
    summary = dict(legal=int(w[:, 0].sum()), stable=int(w.all(1).sum()), hits=hits,
                   aligned=int(exact.sum()), actions=np.bincount(use, minlength=3).tolist(),
                   first=int(w[leg == 1, 0].sum()), five=int(w[leg <= 5, 0].sum()),
                   motion=movement(rows, history), blocks=[], vs_frozen=paired(rows, history, fixed))
    for block in range(3):
        idx = np.flatnonzero(game//8 == block)
        if not len(idx):
            continue
        aligned = exact[idx]
        good = w[idx, 0]
        summary['blocks'].append(dict(n=len(idx), legal=int(good.sum()), first=int(good[0]),
                                      first_five=int(good[:5].sum()), aligned=int(aligned.sum()),
                                      first_aligned=int(np.argmax(aligned))+1 if aligned.any() else None,
                                      first_choices=use[idx[:5]].tolist()))
    return summary


def grade(rows, curve, stream):
    logs = {k: list(policy.history(rows, curve, k, stream)) for k in (*ROLES, 'supplied')}
    summaries = {k: scores(rows, h, logs['supplied'], logs['frozen']) for k, h in logs.items()}
    return dict(roles=summaries,
                carry_vs={k: paired(rows, logs['carry'], h) for k, h in logs.items()},
                trajectory=logs['carry'],
                n=len(rows), games=len({r['game'] for r in rows}),
                first_five=sum(r['leg'] <= 5 for r in rows))


def main():
    if REPORT.exists():
        raise FileExistsError('CL1888 scores already exist')
    data = read(TRIALS)
    verify(data)
    rows = data['rows']
    training = [r for r in rows if r['panel'] == 909]
    assert len(training) == 159
    curve = policy.practice(training)
    report = dict(checks=data['checks'], gate=data['gate'],
                  practice=np.array([r['wins'][0] for r in training]).sum(0).tolist(),
                  native_cpu=data['cpu'], panels={})
    for panel in (914, 1102):
        held = [r for r in rows if r['panel'] == panel]
        if not held:
            continue
        streams = {k: grade(held, curve, k) for k in ('stress', 'clean')}
        if panel == 914 and data['gate'] is not None:
            assert all(streams['stress']['roles'][k]['legal'] == v for k, v in data['gate'].items())
        report['panels'][panel] = streams
        for key, stream in streams.items():
            print(panel, key, stream['n'], {k: s['legal'] for k, s in stream['roles'].items()})
    report.update(cpu=process_time(), pins=pins({Path(__file__), TRIALS,
                  Path('scripts/continual/rally_reuse_score.py'),
                  Path('scripts/continual/rally_reuse_screen.py')}))
    with REPORT.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
