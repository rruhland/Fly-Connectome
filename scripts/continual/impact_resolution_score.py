"""Read CL1512's evaluator measurements without loading the simulator."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .impact_resolution import ARMS, FACTORS, ROOT

LEVELS = tuple(str(f) for f in FACTORS) + ("swap",)


def classify(dy):
    """Retained minus deleted forward velocity, all at the window end."""
    native = dy["1"]
    fine = [dy[k] for k in ("8", "16")]
    robust = all(v*native > 0 and abs(v) >= .5*abs(native) for v in fine)
    reversed_by_depth = native*dy["swap"] < 0
    sensitive = reversed_by_depth and all(abs(v) <= .5*abs(native) for v in fine)
    return dict(robust=robust, reversed_by_depth=reversed_by_depth, sensitive=sensitive)


def account(a, b):
    """Descriptive identity for a paired exit difference. No fitted impact law.

    For each shot, exit = incoming + response * closing * n + tangent.
    Use Δ(xy) = mean(x) Δy + mean(y) Δx, also for the incoming projection.
    """
    first = [r["first"] for r in (a, b)]
    n = np.array([f["axis"] for f in first])
    incoming = np.array([f["incoming"] for f in first])
    exit_velocity = np.array([a["exit"], b["exit"]])
    u = np.array([f["drive"] for f in first])
    closing = u-(n*incoming).sum(axis=1)
    assert min(closing) > 0
    impulse = exit_velocity-incoming
    normal = (impulse*n).sum(axis=1)
    response = normal/closing
    tangent = impulse-normal[:, None]*n

    def diff(x):
        return x[0]-x[1]

    avg = n.mean(axis=0)
    gain = avg*response.mean()
    parts = dict(incident=diff(incoming)-gain*(avg@diff(incoming)),
                 drive=gain*diff(u),
                 orientation=normal.mean()*diff(n)-gain*(incoming.mean(axis=0)@diff(n)),
                 response=avg*closing.mean()*diff(response),
                 tangent=diff(tangent))
    np.testing.assert_allclose(sum(parts.values()), diff(exit_velocity), atol=1e-12, rtol=0)
    return {k:v.tolist() for k, v in parts.items()}


def contrast(row):
    arms = [row[k] for k in ARMS]
    runs = [dict(a["runs"], swap=a["swap"]) for a in arms]
    for a, b in zip(runs, runs[::-1]):
        assert tuple(a) == LEVELS
        orig = a["1"]["first"]
        swap = a["swap"]["first"]
        assert abs(swap["depth_mm"]-b["1"]["first"]["depth_mm"]) < 1e-5
        assert abs(swap["drive"]-orig["drive"]) < 1e-6
        assert swap["face"] == orig["face"] and swap["incoming"] == orig["incoming"]
    first, second = runs
    delta = {}
    for key in ("depth_mm", "drive", "center", "loft_deg", "initial_forward_kick"):
        delta[key] = first["1"]["first"][key]-second["1"]["first"][key]
    for name, i in (("forward", 1), ("up", 2)):
        delta[name] = {k:first[k]["exit"][i]-second[k]["exit"][i] for k in LEVELS}
    far = {k:[a[k]["projection"]["far"] for a in runs] for k in LEVELS}
    return dict(id=row["id"], height=row["height"], legal=[a["legal"] for a in arms],
                projected=far, accounting={k:account(first[k], second[k]) for k in ("1", "16")},
                **delta, **classify(delta["forward"]))


def report(rows):
    expected = {(launch, leg, h) for launch, leg in ((3456, 0), (15766, 0), (8806, 0), (15518, 1))
                for h in (0., -.001, .001)}
    assert len(rows) == len(expected) and {(r["id"], r["leg"], r["height"]) for r in rows} == expected
    records = [contrast(r) for r in rows]
    nominal = [r for r in records if r["height"] == 0.]
    arms = [r[k]["runs"] for r in rows for k in ARMS]
    def residual(i):
        return max(abs(a["8"]["exit"][i]-a["16"]["exit"][i]) for a in arms)
    def counts(group):
        return {k:sum(r[k] for r in group) for k in ("robust", "reversed_by_depth", "sensitive")}
    def matched(k):
        return sum(actual == projected for r in records
                   for actual, projected in zip(r["legal"], r["projected"][k]))
    return dict(nominal=counts(nominal), all=counts(records), max_residual=[residual(j) for j in (1, 2)],
                motion=[float(np.median([abs(r[key]) for r in nominal])) for key in ("drive", "loft_deg")],
                max_forward_residual_pair=max(abs(r["forward"]["8"]-r["forward"]["16"]) for r in records),
                agreement={k:matched(k) for k in LEVELS}, records=records)


def read():
    doc = json.loads((ROOT/"results.json").read_text())
    for p, h in doc["pins"].items():
        assert sha256(Path(p).read_bytes()).hexdigest() == h, p
    for i in range(4):
        baseline = json.loads((ROOT.parent/"cl1511_fault_stability"/f"case-{i}.json").read_text())
        group = [r for r in doc["rows"] if r["id"] == baseline["id"]]
        for r, expected in zip(group, baseline["cases"], strict=True):
            assert r["height"] == expected["height"]
            for k in ARMS:
                assert r[k]["motion"] == expected[k]["sha256"] and r[k]["legal"] == expected[k]["legal"]
                assert r[k]["runs"]["1"]["separation"] == expected[k]["exit"]
    return report(doc["rows"])


if __name__ == "__main__":
    print(json.dumps(read(), allow_nan=False, indent=2))
