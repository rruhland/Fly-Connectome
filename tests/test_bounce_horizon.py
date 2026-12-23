from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.horizon_audit import Matched, report
from scripts.continual.bounce_compete import Competitive
from scripts.continual.bounce_horizon import align
from scripts.continual.shared_moments import Joint


def bank():
    return SimpleNamespace(stride=np.full(5, .08),
                           prior=(None, np.tile(.01*np.eye(8), (8, 1, 1)), np.zeros((8, 8))))


def make():
    return Competitive(SimpleNamespace(model=Joint(bank(), "carry")))


def stream(n=18):
    rng = np.random.default_rng(31)
    ref = np.zeros(5)
    for i in range(n):
        q = ref + rng.normal(size=5)*.02
        end = ref + rng.normal(size=5)*.01
        yield q, ref, end
        ref = end


@pytest.mark.parametrize("mode,source,label", [("aligned", 0, 0), ("recent", 2, 2), ("labels", 0, 2)])
def test_delayed_pairs_keep_current_command_and_continuity(mode, source, label):
    m = make()
    align(m, 2, mode)
    rows = list(stream())
    for j, (q, ref, issued) in enumerate(rows):
        m.observe(2*j, q, ref)
        if j < 3:
            assert m.model.n == 0
        if j == 3:
            assert m.model.n == 5
            assert m.count.tolist() == [1, 0, 0, 0]
            assert m.evidence[0] == pytest.approx(0.)
            np.testing.assert_allclose(m.history[-1][0], rows[source][1])
            np.testing.assert_allclose(m.history[-1][5], (rows[label][2]-rows[label][1])/m.stride)
        m.acknowledge(issued)
        np.testing.assert_allclose(m.expected, issued)
        np.testing.assert_allclose(m.last, (issued-ref)/m.stride)
    assert m.count.tolist() == [15, 14, 13, 12]
    assert m.model.n == 5*sum(m.count)


def test_alignment_uses_measured_endpoint_and_excludes_bad_axis():
    m = make()
    align(m, 2)
    rows = list(stream(4))
    q0, ref0, issued0 = rows[0]
    for j, (q, ref, issued) in enumerate(rows):
        valid = np.ones(5, dtype=bool)
        if j == 0:
            valid[1] = False
        if j == 2:
            valid[3] = False
        m.observe(2*j, q, ref, valid=valid)
        m.acknowledge(issued)
    valid = np.array([True, False, True, False, True])
    np.testing.assert_array_equal(m.pairs[0], valid)
    p = m.proj[0]
    x = np.stack(((q-ref0)/2, (q-rows[-2][0])/2, q0-ref0, *np.zeros((3, 5)))) / m.stride
    y = (issued0-ref0)/m.stride
    np.testing.assert_allclose(p @ m.model.rhs[1], x[:, valid] @ y[valid])
    assert m.model.n == 3


def test_alignment_resets_pending_even_in_warmup():
    m = make()
    align(m, 2)
    q, ref, issued = next(stream())
    m.observe(0, q, ref)
    m.acknowledge(issued)
    with pytest.raises(ValueError, match="Discontinuous"):
        m.observe(2, q, ref)
    for j, (q, ref, issued) in enumerate(stream(3)):
        m.observe(2*j, q, ref)
        m.acknowledge(issued)
    assert m.model.n == 0
    m.reset()
    assert not m.history


def test_no_delay_matches_competitive():
    a, b = make(), make()
    with pytest.raises(ValueError):
        align(a, -1)
    align(a, 0)
    with pytest.raises(ValueError):
        align(a, 1)
    for j, (q, ref, issued) in enumerate(stream()):
        for m in (a, b):
            m.observe(2*j, q, ref)
            m.acknowledge(issued)
    for name, v in vars(a.export()).items():
        np.testing.assert_array_equal(v, getattr(b.export(), name))


def test_matched_endpoints_have_identical_start_support_and_fit():
    audit = Matched(bank(), 1)
    rows = list(stream())
    audit.drop(rows)
    scores = report(audit.rows)
    assert [x["axes"] for x in scores["all"].values()] == [42]*4
    assert len({x["axes"] for x in scores["active"].values()}) == 1
    for delay, fit in enumerate(audit.models):
        m = make()
        align(m, delay)
        for j, (q, ref, issued) in enumerate(rows[:len(rows)-3+delay]):
            m.observe(2*j, q, ref)
            m.acknowledge(issued)
        np.testing.assert_allclose(np.linalg.solve(fit.g+fit.xx, fit.b+fit.xy), m.original(2))
    with pytest.raises(ValueError):
        audit.drop(rows[::2])
