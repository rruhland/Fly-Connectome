"""CL1734. Separate resting pitch from pose and the ensuing direct movement."""
from itertools import product
import json
from pathlib import Path
import resource
from unittest.mock import patch
import gzip

import numpy as np

from . import repeat_cause as grade

ROOT = Path("artifacts/cl1734_level_exchange")
SOURCE = ROOT.parent / "cl1730_readiness_margin/results.json.gz"
FACTORS = tuple("".join(b) for b in product("01", repeat=3))
TICKS = range(-6, 7)
POLARITY = (1, 0, -1)


def pitch(normal):
    """Pitch in the blade's convention. The XZ bearing is independent."""
    return np.arctan2(normal[1], np.hypot(normal[0], normal[2]))


def remount(params, angle):
    """Diagnostic rotation in the evaluator. Keep the gripper and flex fixed."""
    p = np.array(params, dtype=float)
    n = p[121:124].copy()
    delta = angle - pitch(n)
    if delta == 0:
        return p
    h = np.hypot(n[0], n[2])
    if h < 1e-10 or not -np.pi/2 < angle < np.pi/2:
        raise ValueError("Invalid face direction")
    p[108] += delta
    # The native evaluator displaces the face along its normal by flex.
    flex = (p[126] - p[127]) / n[2]
    new = n * (np.cos(angle) / h)
    new[1] = np.sin(angle)
    p[121:124] = new
    p[124:127] += flex * (new - n)
    return p


def translate(film, origin, stop):
    """Recenter already issued joint targets. Hold on the first common stop."""
    u = np.asarray(film["tape"])
    old = np.asarray(film["params"][110:115])
    origin = np.asarray(origin)
    assert 0 < film["start"] < stop <= film["stop"] <= len(u)
    assert np.all(u[:film["start"]] == old)
    assert np.all(u[film["stop"]:] == u[film["stop"] - 1])
    raw = u - old + origin
    raw[stop:] = raw[stop-1]
    v = np.clip(raw, np.maximum(origin - 34, -34), np.minimum(origin + 34, 34))
    assert np.array_equal(v, np.rint(v))
    assert np.max(abs(np.diff(v, axis=0))) <= 8
    assert np.max(abs(np.diff(v[:, 1:4], n=2, axis=0))) <= 8
    changed = np.flatnonzero((v[:stop] != raw[:stop]).any(axis=1))
    return v, changed.tolist()


def lateral_probe(code):
    # Return outgoing Y in place of radius, a write-only output.
    label = "hit[2]=r;"
    assert code.count(label) == code.count("hit[2]") == 1
    return code.replace(label, "hit[2]=v[1];")


def native(row, actor, simulate, shift, lateral):
    film = row[actor]["film"]
    p = np.asarray(film["params"])
    u, clipped = translate(film, p[110:115], film["stop"])
    assert not clipped and np.array_equal(u, film["tape"])
    h = np.stack([simulate(shift(p, tick), u[None])[0] for tick in TICKS])
    for mm, key in ((45, "hits"), (50, "high")):
        n = grade.counts(h, row[actor]["limit"], mm)
        np.testing.assert_array_equal(n, row[actor][key])
    active = h[6, :, 3] > 0
    expected = np.array(film["expected"]).reshape(-1, 5)
    np.testing.assert_allclose(h[6, active], expected, atol=1e-7, rtol=0)
    y = lateral(p, u[None])[0, active, 2]
    return float(abs(h[6, active] - expected).max(initial=0)), y[:2].tolist()


def crossed(row, actor, simulate, shift, lateral):
    films = [row[k]["film"] for k in ("prior", actor)]
    p, q = (np.array(f["params"]) for f in films)
    assert all(f["seed"] == row["seed"] for f in films)
    assert films[0]["start"] == films[1]["start"]
    # Same arm, environment, gravity clock, ball, spin, friction and flex laws.
    shared = np.r_[:110, 115:121, 128:131, 133:136, 138:142]
    np.testing.assert_allclose(p[shared], q[shared], rtol=0, atol=1.e-10)
    stop = min(f["stop"] for f in films)
    deadline = (stop + p[107])/30
    a = [pitch(x[121:124]) for x in (p, q)]
    rec = {}
    for angle, pose in product(range(2), repeat=2):
        params = remount((p, q)[pose], a[angle])
        np.testing.assert_allclose(pitch(params[121:124]), a[angle], atol=1.e-12, rtol=0)
        moves = [translate(f, params[110:115], stop) for f in films]
        commands = np.stack([m[0] for m in moves])
        lifts = []
        y = lateral(params, commands)
        for sign in POLARITY:
            s = params.copy()
            s[106] *= sign
            lifts.append(np.stack([simulate(shift(s, t), commands) for t in TICKS]))
        h = np.stack(lifts)
        base = h[0, 6]
        np.testing.assert_array_equal(np.delete(base, 2, axis=-1), np.delete(y, 2, axis=-1))
        n, high = [grade.counts(h, deadline, mm) for mm in (45, 50)]
        for i, (_, clipped) in enumerate(moves):
            key = f"{angle}{pose}{i}"
            active = (base[i, :, 3] > 0) & (base[i, :, 3] < deadline)
            rec[key] = dict(hits=n[:, :, i].tolist(), high=high[:, :, i].tolist(),
                            contacts=base[i, active].tolist(), drift=y[i, active, 2].tolist(),
                            clipped=clipped)
    for key, k in (("000", "prior"), ("111", actor)):
        for metric in ("hits", "high"):
            old = row[k][metric]
            now = rec[key][metric][0]
            assert all(x <= y for x, y in zip(now, old, strict=True))
            if stop == row[k]["film"]["stop"]:
                assert now == old
    if row["offer"] == 0:
        assert all(r == rec["000"] for r in rec.values())
    return dict(seed=row["seed"], group=row["group"], offer=row["offer"], actor=actor,
                level=p[109], angle_deg=np.degrees(a).tolist(), stop=stop, deadline=deadline,
                z_mm=[x[126]*1000 for x in (p, q)], data=rec)


def counts(rows, key, metric, stress):
    h = np.array([r["data"][key][metric] for r in rows])
    if stress == "nominal":
        return h[:, 0, 6]
    if stress == "timing":
        return h[:, 0].min(axis=1)
    if stress == "joint":
        return h.min(axis=(1, 2))
    raise ValueError(stress)


def summarize(rows, key, metric, stress):
    n = counts(rows, key, metric, stress)
    d = n - counts(rows, "000", metric, stress)
    groups = [int(sum(x for x, r in zip(d, rows, strict=True) if r["group"] == g))
              for g in range(4)]
    return dict(total=int(n.sum()), median=float(np.median(n)),
                reached=[int((n >= t).sum()) for t in (1, 2, 3, 4, 8)],
                gained=int(d.clip(min=0).sum()), lost=int(-d.clip(max=0).sum()),
                first=[int(x) for x, r in zip(n, rows, strict=True) if not r["offer"]],
                group_delta=groups, omit_min=int(d.sum() - max(groups)))


def summary(rows):
    return {key: {f"{stress}_{metric}": summarize(rows, key, metric, stress)
                  for stress in ("nominal", "timing", "joint") for metric in ("hits", "high")}
            for key in FACTORS}


def verify_departures(rows, actors, actual):
    """Match diagnostic velocity to the independent CL1726/1728 native outputs."""
    files = []
    worst = 0
    for k in actors:
        name = "cl1728_grip_control" if k in ("grip", "wrong") else "cl1726_adaptive_level"
        for g in range(4):
            f = ROOT.parent / name / f"check-{g}.json"
            files.append(f)
            checks = json.loads(f.read_bytes())["rows"]
            for i, row in enumerate(rows):
                if row["group"] == g:
                    ref = checks[row["offer"]]
                    assert ref["seed"] == row["seed"]
                    observed = np.asarray(actual[i][k][1])
                    target = ref[k]["calibration"]["actual"]
                    np.testing.assert_allclose(observed, target, rtol=0, atol=1e-7)
                    worst = max(worst, float(abs(observed - target).max(initial=0)))
    return worst, files


def evaluate():
    from . import drop_timing as timing, sliding_impact as fork
    x = grade.read(SOURCE)
    rows, actors = x["rows"], x["modes"]
    assert len(rows) == len({r["seed"] for r in rows}) == 24
    assert set(actors) == {"prior", "adapt", "grip", "reverse", "wrong"}
    files = [SOURCE, ROOT / "PROTOCOL.md", Path(__file__), Path(grade.__file__),
             Path(timing.__file__), Path(fork.__file__), fork.sim.CPP, fork.CONTACT]
    with (fork.runtime() as simulate,
          patch.object(fork, "source", return_value=lateral_probe(fork.source())),
          fork.runtime() as lateral):
        args = (simulate, timing.desynchronize, lateral)
        actual = [{k: native(r, k, *args) for k in actors} for r in rows]
        worst, archive = verify_departures(rows, actors, actual)
        panels = {}
        for k in actors:
            if k != "prior":
                panels[k] = [crossed(r, k, *args) for r in rows]
                print(k, flush=True)
    stats = {k: summary(panel) for k, panel in panels.items()}
    cpu = sum(r.ru_utime + r.ru_stime for r in map(
        resource.getrusage, (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)))
    return dict(panels=panels, stats=stats, cpu=cpu, pins=grade.pins(files + archive),
                error=max(v[0] for d in actual for v in d.values()), drift_error=worst)


if __name__ == "__main__":
    result = evaluate()
    binary = gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0)
    with (ROOT / "results.json.gz").open("xb") as out:
        out.write(binary)
    print(result["cpu"])
