"""Independent checks on CL1427's public-motion estimator and saved comparisons."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import onset_support as support
from scripts.continual.onset_response import OnsetResponse, STEP
from scripts.continual.onset_response_score import arm, ROOT


def prior():
    return json.loads(arm.PRIOR.read_text())['broad']


def trajectory(seed):
    rng = np.random.default_rng(seed)
    u = np.cumsum(rng.normal(size=(12, 3)), axis=0) * .18
    q = np.cumsum(rng.normal(size=(12, 3)), axis=0) * .11
    q[0] = 0.
    return [(i*33., target, reading) for i, (target, reading) in enumerate(zip(u, q, strict=True))]


@pytest.mark.parametrize("startup", [True, False])
def test_prefix_predictions_equal_batch_ridge(startup):
    # Independently construct the Gram matrix from two tapes, then solve
    # each leading principal system without using the online factorization.
    p = prior()
    model = OnsetResponse(p, startup=startup, budget=22)
    tapes = [trajectory(1), trajectory(2)]
    predictions = np.vstack([model.replay(tape) for tape in tapes])
    for joint in range(3):
        taps, states, prefixes, outcomes = [], [], [], []
        for tape in tapes:
            u = np.array([t[1] for t in tape]) / STEP
            q = np.array([t[2] for t in tape]) / STEP
            du = np.diff(u[:, joint], prepend=0.)
            dq = np.diff(q[:, joint], prepend=0.)
            for i in range(len(tape)-1):
                taps.append([du[i-k] if i>=k else 0. for k in range(8)])
                gap = (u[i-1, joint] if i else 0.) - q[i, joint]
                states.append([gap, dq[i], dq[i-1] if i else 0., du[i]])
                prefixes.append((i, u[:min(4, i+1)]))
                outcomes.append(dq[i+1])
        x, s = np.array(taps), np.array(states)
        sub = slice(joint*8, joint*8+8)
        gram = x @ (np.array(p['P'])[sub, sub]*STEP**2) @ x.T
        gram += 2.25*np.exp(-np.sum((s[:, None]-s[None])**2, axis=2)/72.)
        if startup:
            for a, (i, u) in enumerate(prefixes):
                for b, (j, v) in enumerate(prefixes):
                    if i == j and i < 8:
                        gram[a,b] += 9*np.exp(-np.mean((u-v)**2)/72.)
        base = x @ np.array(p['mean'])[sub]
        residual = outcomes - base
        fitted = base.copy()
        for n in range(1, len(taps)):
            fitted[n] += gram[n, :n] @ np.linalg.solve(gram[:n, :n]+np.eye(n), residual[:n])
        np.testing.assert_allclose(predictions[:, joint], fitted*STEP, rtol=0., atol=1.e-12)


def test_new_receipt_and_future_cannot_change_prediction():
    first, other = trajectory(3), trajectory(4)
    model = OnsetResponse(prior(), budget=22)
    model.replay(trajectory(1))
    expected = model.replay(first, learn=False)
    np.testing.assert_array_equal(model.replay(first, learn=False), expected)
    assert model.n == 11
    # The command and measurement at index four are unknown at index three.
    new = model.replay(first[:4] + other[4:], learn=False)
    np.testing.assert_array_equal(new[:4], expected[:4])
    assert not np.allclose(new[4:], expected[4:])


def test_unpaired_and_out_of_budget_samples_do_not_train():
    model = OnsetResponse(prior(), budget=1)
    with pytest.raises(ValueError):
        model.observe([0., 0., 0.])
    with pytest.raises(ValueError):
        model.predict([0., np.nan, 0.])
    with pytest.raises(ValueError):
        model.replay(trajectory(1))
    assert model.n == 0
    model.predict([1., 2., 3.])
    with pytest.raises(ValueError):
        model.predict([3., 2., 1.])
    model.reset()
    assert model.n == 0
    model.replay(trajectory(1)[:2])
    assert model.n == 1


def test_subset_uses_first_command_only_and_keeps_order():
    history = [(i, trajectory(i)) for i in range(10)]
    test = trajectory(31)
    selections = []
    for near in (True, False):
        subset = support.subset(history, test[:1], near=near)
        assert subset == support.subset(history, test[:1]+trajectory(37)[1:], near=near)
        keys = [k for k, _ in subset]
        assert keys == sorted(keys) and all(len(t)==9 for _, t in subset)
        selections.append(set(keys))
    assert selections[0].isdisjoint(selections[1])


def test_archived_comparison_and_pins():
    d, s = (json.loads((ROOT/f'{name}.json').read_text()) for name in ('results', 'support'))
    for result in (d, s):
        for path, digest in result['pins'].items():
            assert sha256(Path(path).read_bytes()).hexdigest() == digest
    assert d['digest'] == s['digest']
    desk = d['desk']
    assert desk['events'] == 6 and desk['held_events'] == 3
    assert desk['counts']['opening'] == 40 and desk['counts']['all'] == 197
    assert len(d['rooms']) == 4 and len(s['rows']) == 8
    for r in s['rows']:
        assert all(int(k)<int(r['id']) for name in ('near', 'far') for k in r[name]['keys'])
        assert set(r['near']['keys']).isdisjoint(r['far']['keys'])
