"""CL877. Locate changes in sign conditional on the actual observed opening states."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import bound_labels as limited, bound_labels_score as proof

ROOT = Path('artifacts/cl877_turn_source')
base = limited.job
motion = proof.old.opening.check.motion


def contrast(records, limits, measured):
    stride, lo, hi = limits
    output = []
    for name, replace in [('observed', ()), ('one', (1,)), ('two', (2,)), ('both', (1, 2)),
                          ('longer', (3, 4)), ('all', (1, 2, 3, 4))]:
        ds = []
        for h, ref, u, other in records:
            change = other if h in replace else u
            ds.append(np.clip(ref+change*stride, lo, hi)-ref)
        turns = [motion.reversals(np.degrees(v)*60) for v in np.asarray(ds).T]
        if not replace:
            np.testing.assert_array_equal(turns, measured)
        output.append((name, turns))
    return dict(output)


def inspect(module, index, files):
    from . import follow_games as live
    from .second_encounter import worker, digest
    role = module.ROLES[index]
    path = module.ROOT/role/f'live-{index}.json.gz'
    evidence = module.ROOT/'results.json'
    files.update([path, evidence])
    data = worker._read(path)
    assert all(digest(p) == v for p, v in data['pins'].items())
    results = worker._read(evidence)
    limits = limited.model.job.engine.motor.Motor(False).limits[:, :5]
    coef = base.prior('baseline', worker._read(base.ORIGINAL))[0]
    original = limited.model.Follow.__call__
    requests = []

    def capture(actor, j, q, ref):
        if not j:
            requests.append([])
        dq = np.zeros(5) if not j else (q-actor.previous)/actor.stride
        state = np.stack(((q-ref)/actor.stride, dq, actor.last, actor.older))
        u = original(actor, j, q, ref)
        left = actor.t-j
        if left <= -2:
            assert not np.any(u)
            other, h = u, 0
        else:
            h = max(1, left)
            assert h <= 4
            gap = ((actor.target-ref)/actor.stride+(h-left)*actor.code[3])/h
            x = np.vstack((gap, actor.code[1:], state))
            np.testing.assert_array_equal(u, np.clip(actor.coef[h-1]@x, -.8, .8))
            other = np.clip(coef[h-1]@x, -.8, .8)
        requests[-1].append((h, ref.copy(), u.copy(), other))
        return u

    def reissue(i):
        assert i == index
        deck = worker._read(live.panel.ALLOCATION)['deck']
        ready = data['games'][0]['points'][0]['obs'][0][3]
        live.replay.check(None, data, deck, ready)

    with patch.object(live.replay, 'run', reissue), patch.object(limited.model.Follow, '__call__', capture):
        module.run(4+index)
    assert len(requests) == sum(len(g['requests']) for g in data['games'])
    rows = []
    cursor = 0
    for g, w in zip(data['games'], results['openings'][role], strict=True):
        start = g['requests'][0]['tick']
        p = g['points'][0]
        records = requests[cursor][:30]
        cursor += len(g['requests'])
        for j in range(30):
            u = np.array(p['actions'][start+j][:5])
            ref = np.array(p['obs'][start+j][3])
            if j == len(records):
                records.append((0, ref, u, u))
            np.testing.assert_array_equal(records[j][1], ref)
            np.testing.assert_array_equal(records[j][2], u)
        rows.append(contrast(records, limits, w['reference']['turns']))
    return dict(rows=rows, sums={k: np.sum([r[k] for r in rows], axis=0).tolist() for k in rows[0]})


def report():
    from .second_encounter import worker, digest
    start = process_time()
    files = {base.ORIGINAL, Path(__file__), Path(motion.__file__), Path(limited.__file__),
             Path(base.__file__), Path(proof.__file__), Path(limited.model.__file__)}
    results = {}
    for module, i in ((base, 2), (limited, 0), (limited, 1), (limited, 2)):
        role = module.ROLES[i]
        results[role] = inspect(module, i, files)
        print(role, results[role]['sums'], flush=True)
    worker._write(ROOT/'results.json', dict(roles=results, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    report()
