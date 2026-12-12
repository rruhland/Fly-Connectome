"""Check historical public table observations for lower-speed TT1066 impact pairs."""
from pathlib import Path
from time import process_time

import numpy as np

from . import tt1066_collision_transfer as collision
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt1496_table_support")
ARCHIVE = ROOT.parent / "tt1155_practice_archive/summary.json"
SLOW = ROOT.parent / "tt882_slow_tempo"
GROUPS = ROOT.parent / "tt865_return_transfer/protocol.json"
EARLIER = [ROOT.parent / "tt392_mixed_demonstrations/teacher.json.gz",
           *[ROOT.parent / f"tt427_mixed_history/practice-{i}.json.gz" for i in range(1, 5)]]
BOUNCE = ROOT.parent / "tt1495_transfer_support/summary.json"


def checked(path, pins):
    assert _hash(Path(path)) == pins[str(path)]
    return _read(Path(path))


def broad():
    archive = _read(ARCHIVE)
    for item in archive["points"]:
        f, j = item["source"], item["point"]
        record = checked(f, archive["pins"])
        point = record["points"][j] if "points" in record else record["point"]
        assert len(point["windows"]) == item["n"]
        for k, w in enumerate(point["windows"]):
            yield (f, j, k), w


def slow():
    p = _read(SLOW / "protocol.json")
    summary = _read(SLOW / "summary.json")
    assert summary["protocol"] == _hash(SLOW / "protocol.json")
    groups = checked(GROUPS, p["pins"])["groups"]
    for r in summary["rows"]:
        f, j, k = r["file"], r["j"], r["k"]
        z = checked(f, p["pins"])
        if r["panel"] == 865:
            if z["physical"]:
                z = z["physical"]
            else:
                f = groups[z["panel"]][z["index"]]
                z = checked(f, p["pins"])
        z = z.get("live", z)
        pt = z["points"][j] if "points" in z else z["point"]
        yield (f, j, k), pt["windows"][k]


def public(window):
    return dict(t=window["t"], ticks=[dict(q=v["q"], x=v["x"]) for v in window["ticks"]],
                outgoing=window.get("outgoing"))


def reversals(ticks):
    """Segment the early full histories by their optical direction only."""
    start = None
    for i, h in enumerate(ticks):
        x = h["x"]
        if x is None:
            continue
        if start is None and x[4] < -.85 and x[1] < -.5:
            start = i
        elif start is not None and x[4] > .85:
            yield dict(t=start, ticks=ticks[start:i], outgoing=[[i, x]])
            start = None


def earlier():
    for f in EARLIER:
        for j, p in enumerate(_read(f)["rows"]):
            if "tt392" in p:
                z = p["tt392"]
                ticks = [dict(x=x, q=q) for x, q in zip(z["x"], z["q"], strict=True)]
            else:
                ticks = [dict(x=h["camera"], q=h["q"]) for h in p["tt408"]["sensor"]]
            for w in reversals(ticks):
                yield (str(f), j, w["t"]), w


def radius_mm(arm, w, speed):
    """Estimate radial offset at the accepted TT1066 crossing, as a diagnostic only."""
    h = w["ticks"]
    pose = arm.pose(np.array([v["q"] for v in h]))
    g = np.array([0., 0., -9.81])
    for i in range(2, len(h)):
        x = h[i-1]["x"]
        if x is None or x[4] >= -.85:
            continue
        p, v = np.array(x).reshape(2, 3)
        n = pose[i-1, 3:]
        if v @ n > 0:
            n = -n
        a = (p - pose[i-1, :3]) @ n - .026
        b = (p + v/60 - pose[i, :3]) @ n - .026
        if a >= 0 >= b:
            dt = a / (a-b) / 60
            u = (pose[i, :3] - pose[i-1, :3]) * 60
            if np.isclose(-(v + g*dt - u) @ n, speed, atol=1e-10, rtol=0):
                offset = p - pose[i-1, :3] + (v - u)*dt + .5*g*dt**2
                return float(np.linalg.norm(offset - (offset @ n)*n) * 1000)
    raise ValueError("No matching crossing")


def describe(rows, bounce, lower):
    speeds = np.array([r["pair"][0] for r in rows if r["pair"] is not None])
    return dict(windows=len(rows), outgoing=sum(r["outgoing"] for r in rows),
                accepted=len(speeds), minimum=float(min(speeds)) if speeds.size else None,
                median=float(np.median(speeds)) if speeds.size else None,
                in_bounce=int(np.sum((speeds >= bounce["minimum"]) & (speeds <= bounce["maximum"]))),
                below_2_5=int(np.sum(speeds < 2.5)),
                moderate=int(np.sum((speeds >= 2.5) & (speeds < lower))))


def run():
    start = process_time()
    arm = collision.A.Arm()
    bounce = _read(BOUNCE)["crossing_mps"]
    lower = min(x for x, _ in _read(collision.MODEL)["observations"])
    rows = {}
    for label, cohort in (("broad", broad()), ("slow", slow()), ("earlier", earlier())):
        for key, w in cohort:
            sample = public(w)
            result = collision.sample(arm, sample)
            if key in rows:
                assert rows[key]["pair"] == result and rows[key]["cohorts"] == ["broad"]
                rows[key]["cohorts"].append(label)
            else:
                rows[key] = dict(key=key, cohorts=[label], outgoing=bool(sample["outgoing"]), pair=result)
                if result and result[0] < lower:
                    rows[key]["radius_mm"] = radius_mm(arm, sample, result[0])
    stats = {label: describe([v for v in rows.values() if label in v["cohorts"] or label == "all"],
                             bounce, lower) for label in ("broad", "slow", "earlier", "all")}
    files = [*EARLIER, ARCHIVE, SLOW / "summary.json", SLOW / "protocol.json", GROUPS, BOUNCE,
             collision.MODEL, collision.A.MODEL, Path(collision.__file__).relative_to(Path.cwd()),
             Path(__file__).relative_to(Path.cwd())]
    ROOT.mkdir(exist_ok=True)
    _write(ROOT / "summary.json", dict(stats=stats, bounce=bounce, lower=lower,
                                        pins={str(f): _hash(f) for f in files}, rows=list(rows.values())))
    print(stats, process_time() - start)


if __name__ == "__main__":
    run()
