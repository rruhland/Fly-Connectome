"""CL1740. Independent sequential fits and convolution on the archived receipts."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import cross_axis, stroke_order as study


@pytest.fixture(scope="module")
def results():
    return json.loads(gzip.decompress((study.ROOT / "results.json.gz").read_bytes()))


def test_scaling_and_reversal():
    steps = np.zeros((31, 5))
    steps[:5, 1] = [1, 3, 4, 0, -2]
    tape = steps.cumsum(axis=0)
    f, r = study.paired(tape)
    np.testing.assert_array_equal(f[:5, 1], [0, 2, 4, 4, 3])
    np.testing.assert_array_equal(r[11:16, 1], [-1, -1, 1, 3, 3])
    np.testing.assert_array_equal(f[15:], r[15:])
    tape[-1, 1] += 1
    with pytest.raises(ValueError):
        study.paired(tape)
    with pytest.raises(ValueError):
        study.paired(np.vstack([np.full((16, 5), 8), np.zeros((15, 5))]).cumsum(axis=0))


def test_archive_and_recount(results):
    for path, expected in results["pins"].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == expected
    assert results["roles"] == list(study.ROLES)
    assert results["missing"] == ["game5/point1/tick314"]
    blocks = results["blocks"]
    assert len(blocks) == len({(b["group"], b["arm"]) for b in blocks}) == 32
    assert len({r["seed"] for b in blocks for r in b["rows"]}) == 24
    out = json.loads(json.dumps(study.report(blocks), default=lambda x: x.tolist()))
    assert all(v == results[k] for k, v in out.items())
    reference = json.loads(gzip.decompress(study.SOURCE.read_bytes()))
    for b, old in zip(blocks, reference["histories"], strict=True):
        assert b["arm"] == old["arm"] and b["group"] == old["group"]
        assert b["initial"][8:] == b["final"][8:]
        assert b["rows"][0]["pitch"][2:4] == b["rows"][0]["pitch"][6:8]
        for r, original in zip(b["rows"], old["rows"], strict=True):
            assert r["seed"] == original["seed"]
            assert r["tail_intervals"] == 15
            for key in ("pitch", "hits", "floor", "high", "issued", "turns", "tail"):
                assert r[key][:2] == original[key][:2]


def test_excitation_and_sequential_learning(results):
    prior = json.loads(Path("artifacts/cl952_body_recheck/priors.json").read_bytes())["broad"]
    for b in results["blocks"]:
        observers = [cross_axis.Response(prior, "ordinary") for _ in range(2)]
        for f, r in zip(*b["receipts"], strict=True):
            assert f[0] == r[0] and f[0].startswith(f"game{2*b['group']}/")
            np.testing.assert_array_equal(f[1][:16], r[1][:16][::-1])
            assert not np.any(f[1][16:]) and not np.any(r[1][16:])
            for model, (_, du, q) in zip(observers, (f, r), strict=True):
                taps = np.zeros((3, 8))
                for step, change in zip(du, np.diff(q, axis=0), strict=True):
                    taps[:, 1:] = taps[:, :-1].copy()
                    taps[:, 0] = np.asarray(step) * cross_axis.STEP
                    model.update(taps, change * cross_axis.STEP)
            np.testing.assert_allclose(observers[0].p, observers[1].p, atol=1e-11, rtol=0)
        for j, model in enumerate(observers):
            np.testing.assert_allclose(model.w, b["initial"][2+j], atol=1e-11, rtol=0)


def test_held_out_table_predictions(results):
    for b in results["blocks"]:
        for stage, bank in (("before", "initial"), ("after", "final")):
            for j, w in enumerate(b[bank]):
                errors = []
                for name, du, enc in b["probes"]:
                    assert name.startswith(f"game{2*b['group']+1}/")
                    y = np.diff(enc, axis=0)
                    pred = np.stack([np.convolve(channel, kernel)[:len(du)] for channel, kernel in
                                     zip(np.asarray(du).T, np.reshape(w, (3, 8)), strict=True)], axis=1)
                    errors.append([abs(pred[:n] - y[:n]).mean() for n in (5, 16)])
                np.testing.assert_allclose(np.mean(errors, axis=0), b[stage][j], atol=1e-11, rtol=0)


def test_frozen_commands_equal_disabling_updates(results):
    from scripts.continual import transfer_impulses as source

    with source.run.runtime() as play:
        for group, hist in enumerate(source.films.histories([])):
            for b in results["blocks"]:
                if b["group"] != group:
                    continue
                frozen = source.run.start(2)
                frozen[:, :24] = b["initial"][8:]
                unchanged = frozen.copy()
                for e, row in zip(hist, b["rows"], strict=True):
                    p = source.table.condition(e, b["arm"], None)
                    x = np.repeat(source.fit.baseline(e)[None], 2, axis=0)
                    u, _ = play(p, e, x, frozen, learning="fixed")
                    np.testing.assert_array_equal(u[:, :, 1:4], row["pitch"][8:])
                    np.testing.assert_array_equal(frozen, unchanged)
