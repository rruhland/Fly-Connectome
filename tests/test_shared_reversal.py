"""CL1895. Rate interpolation, gates, mechanical identity and archived grades."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import shared_reversal as law, shared_reversal_replay as replay
from scripts.continual import shared_reversal_score as score, shared_reversal_plot as plot


def test_public_clock_gate_and_time_shift():
    for i in range(5):
        for mode in law.ROLES[:-1]:
            assert law.signed_weight(i, 1, .65, 1., mode) == 0.
    for count, ratio in ((0,.62), (2,.61), (1,.52), (1,.73)):
        assert law.signed_weight(7, count, ratio, 1.) == 0.
        assert law.signed_weight(7, count, ratio, 1., "clock") == 0.
        assert law.signed_weight(7, count, ratio, 1., "fixed") == .75
    assert law.signed_weight(7, 1, .72, 1., "early") == -.75
    assert law.signed_weight(7, 1, .53, 0., "late") == .75
    assert law.signed_weight(7, 1, .62, .5) == 0.
    assert law.signed_weight(7, 1, .62, None) == 0.
    with pytest.raises(ValueError):
        law.signed_weight(7, 1, .62, .5, "maximum")


def test_rate_interpolation_preserves_limits_and_origin_damping():
    rng = np.random.default_rng(150)
    x = rng.normal(size=(10, 35))
    original = x.copy()
    w = rng.uniform(-1., 1., (4,10))
    z = law.blend(x, w)
    np.testing.assert_array_equal(original, x)
    np.testing.assert_array_equal(z[:,:,:2], np.repeat(x[None,:,:2],4,axis=0))
    v, u = rng.uniform(-8,8), rng.uniform(-34,34)
    f = rng.normal(size=11)
    f[0], f[2], f[3] = 1., u/24., v/8.
    def rate(row):
        return row[...,2:].reshape(*row.shape[:-1],3,11) @ f +.32*v-.10*u
    expected = (1-abs(w[:,:,None]))*rate(x) + 8*w[:,:,None]
    np.testing.assert_allclose(rate(z), expected, atol=1.e-12)
    with pytest.raises(ValueError):
        law.blend(x, np.full((4,10), 1.01))


def test_future_frames_do_not_change_prefix():
    frames = [dict(effect=dict(n=1), choice=dict(ratio=.64, originalH=9-i)) for i in range(18)]
    seed = np.zeros((18,35))
    u, w = replay.variants(seed, frames)
    for f in frames[7:]:
        f["choice"]["ratio"] = .92
    v, _ = replay.variants(seed, frames)
    np.testing.assert_array_equal(u[:,:7], v[:,:7])
    assert not np.array_equal(u[1], v[1])
    np.testing.assert_array_equal(w[-1], [0]*5+[-1]*2+[1]*2+[-1]*9)
    np.testing.assert_array_equal(w[0], 0.)


def test_original_scores_and_receipts_preserved():
    data = replay.read(replay.DATA)
    assert replay.LOCK == sha256(replay.PLAN.read_bytes()).hexdigest()
    for p, h in data["pins"].items():
        assert sha256(Path(p).read_bytes()).hexdigest() == h
    assert [len(x) for x in data["holds"].values()] == [4,2,4,4,4]
    for name, rows in data["rows"].items():
        for row in rows:
            for role in law.ROLES:
                d = row[role]
                assert d["floor"] == min(d["shifts"]) and d["n"] == d["shifts"][6]
                if row["start"] is None:
                    assert d["first"] is None and d["n"] == 0
                else:
                    n = row["start"]+5
                    assert d["pitch"][:n] == row["base"]["pitch"][:n]
                    if d["motion"]["tail_frames"] == 15:
                        assert d["complete"] == pytest.approx(d["motion"]["tail"])


def test_matched_summaries_and_control_forks():
    data = replay.read(replay.DATA)
    result = score.summarize(data)
    assert result == json.loads(score.RESULT.read_bytes()) and not result["advance"]
    p = result["panels"]
    assert p["development"]["maximum"]["n"] == 11
    assert p["varied"]["camera"]["comparison"]["base"]["lost"] == 2
    assert p["raised80"]["camera"]["comparison"]["base"]["saved"] == [0,2,0]
    assert p["lively"]["camera"]["changed"] == 0 and p["lively"]["fixed"]["n"] == 32


def test_post_hoc_change_inventory():
    cases = plot.changes(replay.read(replay.DATA))
    assert cases == json.loads(plot.FILE.read_bytes())
    assert len(cases) == 9
    assert all(r["base"][0]["rise"] > r["camera"][0]["rise"] for r in cases)
    assert sum(r["delta"] > 0 for r in cases) == 4
