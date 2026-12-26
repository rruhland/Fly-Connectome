import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.continual import filtered_drive_delivery as d


def test_axis_split_is_exact_and_reverses_with_the_contrast():
    normal, other = np.array([[0., 1., 0.]]), np.array([[1., 0., 0.]])
    v, alt = np.array([[0., 1., 3.]]), np.array([[2., 0., 2.]])
    x = d.parts(normal, v, other, alt, np.array([1.25]))
    np.testing.assert_allclose(x, [[.5, .5, .25]])
    np.testing.assert_allclose(d.parts(other, alt, normal, v, np.array([-1.25])), -x)


def test_exact_tapes_and_matched_clock():
    records = json.loads(gzip.decompress((d.ROOT/"tapes.json.gz").read_bytes()))
    audit = json.loads((d.ROOT/"results.json").read_text())
    prior = json.loads((d.model.old.ROOT/"results.json").read_text())
    for source in (records, audit):
        for f, pin in source["pins"].items():
            assert sha256(Path(f).read_bytes()).hexdigest() == pin
    nominal = [r for r in prior["rows"] if r["height"] == 0.]
    assert [r["game"] for r in audit["rows"]] == list(range(12))
    for saved, row, tape in zip(nominal, audit["rows"], records["rows"], strict=True):
        assert saved["id"] == row["id"] == tape["id"]
        assert d.digest(tape["tape"]) == saved["drive"]["sha256"]
        assert row["onset"] == row["first"]+1
        assert row["whole"][0] < 0
        assert row["predicted"][2][0] > 0 > row["effect"][2][0]
        np.testing.assert_allclose(np.sum(row["split"], axis=1), np.array(row["effect"])[:, 0])
        assert np.max(np.array(row["split"])[:, 0]) < 0


def test_diagnostic_joint_tracking():
    """Additional diagnostic. Scale each axis by its reference stride."""
    m = d.model
    records = json.loads(gzip.decompress((d.ROOT/"tapes.json.gz").read_bytes()))
    rows = json.loads((d.ROOT/"results.json").read_text())["rows"]
    source = d.ROOT.parent/"cl1507_response_transfer/carry/live-0.json.gz"
    games = json.loads(gzip.decompress(source.read_bytes()))["games"]
    filters = np.array(json.loads((m.old.ROOT/"results.json").read_text())["filters"])
    limits = np.load(d.ROOT.parent/"cl242_recall_games/motor.npz")["limits"][:, :5]
    samples = []
    for g, t, r in zip(games, records["rows"], rows, strict=True):
        pt, = g["points"]
        i = g["requests"][0]["tick"]
        history = np.array([x[3] for x in pt["obs"][i+1-filters.shape[1]:i+1]])
        at = r["at"]
        n = int(np.ceil(at))+1
        original = np.array([[pt["obs"][j][2], pt["actions"][j][:5]] for j in range(i, i+n)])

        def trace(x):
            q = x[:, 0]
            f = m.response(q[0], history, limits, filters, x[:, 1])[:n]
            return np.array([q, f])/limits[0]

        delta = trace(np.array(t["tape"])[:n])-trace(original)
        start, before, center = np.stack([m.interpolate(q, np.array([r["first"]+1, at-1., at]))
                                          for q in delta], axis=1)
        samples.append([start, center, center-before])
    data = np.array(samples)
    assert np.sum(np.prod(data[:, 0], axis=1) > 0) == 59
    assert np.sum(np.argmax(abs(data[:, 1, 0]-data[:, 1, 1]), axis=1) == 1) == 10
    np.testing.assert_allclose(np.median(data[:, 1:, :, 1], axis=0),
                               [[-.2567, 0.], [.0033, .0805]], atol=.0001)
