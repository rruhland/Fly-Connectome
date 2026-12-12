"""Check selection inputs, equal response budgets, launch exclusions and historical labels."""

import numpy as np

from scripts.experimental import tt1159_coached_transfer as X


A, B, C, D = X.A, X.B, X.C, X.D


def test_archive_is_pinned_and_independent():
    for path in [A.SUMMARY, B.PLAN, C.PLAN, D.SUMMARY, X.PLAN]:
        assert all(A.digest(f) == h for f, h in A.load(path)['pins'].items())
    source = A.load(A.SUMMARY)
    points = source['points']
    assert len(points) == len(set(p['fingerprint'] for p in points)) == len(set(p['launch'] for p in points))
    assert all(A.digest(f) == h for f,h in source['archive'].items())
    with np.load(A.PUBLIC) as public:
        counts = np.bincount(public['episode'], minlength=len(points))
        assert counts.tolist() == [p['n'] for p in points]
        assert len(np.unique(public['key'], axis=0)) == len(public['paid'])
    assert A.digest(B.SELECTED) == A.load(B.SUMMARY)['indices']
    assert A.digest(D.LESSONS) == A.load(D.SUMMARY)['lessons']
    assert not set(p['launch'] for p in points).intersection(r['launch'] for r in C.held())


def test_public_selection_reproduces_without_endpoints_or_motor_traces():
    with np.load(A.PUBLIC) as f, np.load(B.SELECTED) as chosen:
        public = {k:f[k] for k in ('key','episode','paid','distance')}
        recomputed = B.select(public, A.load(B.PLAN))
        for role, rows in recomputed.items():
            np.testing.assert_array_equal(rows, chosen[role])
            assert public['paid'][rows].all()
            assert all(len(set(public['episode'][examples])) == 48 for examples in rows)
    x = np.array([0,0,0,1,2,2])
    np.testing.assert_allclose(B.mass(x, np.ones(len(x), bool)), np.array([1,1,1,3,1.5,1.5])/9.)


def test_matched_primary_motor_budget():
    logs = A.load(C.TRIALS)
    report = A.load(C.MOTOR)
    assert A.digest(C.TRIALS) == report['trials']
    assert A.digest(C.ORDER) == A.load(C.OPTICS)['nearest']
    arrays = {}
    with np.load(C.ORDER) as order, np.load(B.SELECTED) as chosen:
        for condition, n in B.CHECK.items():
            idx = order[condition]
            assert idx.shape == (len(logs), n, 4)
            for j in range(n):
                assert np.isin(idx[:, j], chosen[condition][j, :24]).all()
            labels = []
            for r, turns in zip(logs, idx, strict=True):
                replies = dict(zip(r['rows'], r['legal'], strict=True))
                labels.append([[replies[i] for i in turn] for turn in turns])
            arrays[condition] = np.array(labels)
    held = C.held()
    assert [r['paid'] for r in held] == [r['original'] for r in logs]
    assert C.motor_summary(held, arrays) == report['stats']
    assert sum(m.size for m in arrays.values()) == report['slots']
    assert sum(len(r['rows']) for r in logs) == report['unique']


def test_teacher_exclusions_and_repeat_labels():
    labels, repeated, tested, successes = {}, 0, 0, 0
    with np.load(A.PUBLIC) as data, np.load(D.LESSONS) as taught:
        episode = data['episode']
        assert not data['paid'][taught['rows']].any()
        assert len(set(episode[taught['rows']])) == len(taught['rows'])
        assert len(set(episode[taught['active']])) == len(taught['active'])
    first = A.load(C.TRIALS)
    second = A.load(X.TRIALS)
    report = A.load(X.SUMMARY)
    assert A.digest(X.TRIALS) == report['trials']
    for a, b in zip(first, second, strict=True):
        assert a['source'] == b['source']
        old = dict(zip(a['rows'],a['legal'],strict=True))
        new = dict(zip(b['rows'],b['legal'],strict=True))
        common = old.keys() & new.keys()
        assert len(common) == b['repeated']
        assert all(old[k] == new[k] for k in common)
        repeated += len(common)
        if not a['original']:
            tested += len(old.keys() | new.keys())
            successes += int(any(old.values()) or any(new.values()))
        for mode, ids in b['nearest'].items():
            assert len(set(episode[ids])) == len(ids) == 4
            labels.setdefault(mode, []).append([[new[j] for j in ids]])
    assert repeated == report['repeated']
    assert C.motor_summary(C.held(), {k:np.array(v) for k,v in labels.items()}) == report['stats']
    assert (tested, successes) == (1714, 16)
