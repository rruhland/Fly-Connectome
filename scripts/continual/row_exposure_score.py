"""CL1708. Matched read-only score of archived camera marks. No rendering or motion."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean, median

from . import sensor_residual as residual
from .row_exposure import FILM, ROOT, SCANS, desk, digest, pins

RESULTS = ROOT / "results.json"
ROLES = ("desk", *SCANS, *(f"{mode}_corrected" for mode in SCANS))


def load():
    data = json.loads(gzip.decompress(FILM.read_bytes()))
    if data["inputs"] != pins():
        raise ValueError("Changed reconstruction inputs")
    modes = data["modes"]
    old = json.loads((desk.ROOT / "fast.json").read_bytes())
    if modes["global"]["frames"] != old["frames"] or modes["global"]["held_px"] != old["held_px"]:
        raise ValueError("Incorrect simultaneous control")
    model = residual.fit(residual.pairs()[:4], False)
    frames = desk.rows("optical")
    trials = []
    for i in range(8):
        actual = [r for r in frames if int(r["id"]) == i + 51]
        observed = [dict(read=float(r["read_ms"]) / 1000, frame=float(r["frame_ms"]) / 1000,
                         wrist=r["wrist"] == "1", ratio=desk.number(r["ball_radius_ratio"]),
                         gap=desk.number(r["gap_r"])) for r in actual]
        group = dict(desk=observed)
        for mode, scan in SCANS.items():
            if modes[mode]["scan_s"] != scan:
                raise ValueError("Changed row schedule")
            marks = modes[mode]["frames"][i]
            corrected = []
            history = residual.History()
            for r, target in zip(marks, observed, strict=True):
                if (r["frame"], r["read"]) != (target["frame"], target["read"]):
                    raise ValueError("Mismatched timestamp")
                x = history.observe(r["frame"], r["gap"], r["ratio"])
                value, _ = model.predict("local", x, r["ratio"], r["wrist"])
                corrected.append(dict(r, ratio=value))
            group[mode] = marks
            group[mode + "_corrected"] = corrected
        trials.append(group)
    return trials


def lows(rows):
    marks = [r for r in rows if r["read"] >= 0 and r["gap"] is not None]
    return [(b["frame"], c["read"]) for a, b, c in zip(marks, marks[1:], marks[2:])
            if b["gap"] < min(3.8, a["gap"], c["gap"])][:2]


def size(r):
    return r["ratio"] is not None and .65 < r["ratio"] < 1.45


def summarize(group, mode):
    rows, control, target = group[mode], group["global"], group["desk"]
    early = [i for i, r in enumerate(target) if 0 <= r["read"] < .15]
    common = [i for i in early if all(m[i]["ratio"] is not None for m in group.values())]
    late = [i for i, r in enumerate(target) if r["read"] >= .45]
    pairs = list(zip(rows, control, strict=True))
    gaps = [(r, c) for r, c in pairs if r["gap"] is not None and c["gap"] is not None]
    visible = [i for i in early if rows[i]["ratio"] is not None]
    wrist = [r["wrist"] != t["wrist"] for r, t in zip(rows, target, strict=True)]
    return dict(
        total=len(rows), early=len(early), common=len(common), visible=len(visible),
        radius_abs=[abs(rows[i]["ratio"] - target[i]["ratio"]) for i in common],
        large=any(rows[i]["ratio"] > 1.45 for i in visible),
        oversized=sum(rows[i]["ratio"] > 1.45 for i in visible),
        size_disagree=sum(size(rows[i]) != size(target[i]) for i in early),
        size_changed=sum(size(rows[i]) != size(control[i]) for i in early),
        ratio_delta=[abs(rows[i]["ratio"] - control[i]["ratio"]) for i in common],
        side_changed=sum((r["ratio"] is None) != (c["ratio"] is None) for r, c in pairs),
        gap_delta=[abs(r["gap"] - c["gap"]) for r, c in gaps],
        gap_visible=sum(r["gap"] is not None for r in rows),
        wrist_changed=sum(r["wrist"] != c["wrist"] for r, c in pairs),
        wrist_seen=sum(r["wrist"] for r in rows), wrist_mismatch=sum(wrist),
        late=len(late), late_seen=sum(rows[i]["wrist"] for i in late),
        late_mismatch=sum(wrist[i] for i in late), lows=lows(rows))


def aggregate(records, role):
    rows = [a[role] for a in records]
    def values(key):
        return [v for r in rows for v in r[key]]
    totals = {key: sum(r[key] for r in rows) for key in rows[0]
              if key not in ("radius_abs", "gap_delta", "ratio_delta", "lows")}
    stats = {}
    for k in ("ratio_delta", "gap_delta", "radius_abs"):
        data = values(k)
        stats[k] = dict(n=len(data), mean=mean(data), median=median(data), maximum=max(data))
    timing = []
    for j in (0, 1):
        matched = [(a[role]["lows"][j], a["global"]["lows"][j]) for a in records
                   if min(len(a[role]["lows"]), len(a["global"]["lows"])) > j]
        timing.append(dict(seen=sum(len(r["lows"]) > j for r in rows), paired=len(matched),
                           low_changed=sum(m[0] != g[0] for m, g in matched),
                           read_changed=sum(m[1] != g[1] for m, g in matched),
                           max_read_ms=1000 * max((abs(m[1] - g[1]) for m, g in matched), default=0)))
    return dict(**totals, **stats, timing=timing,
                attempt_mae=mean(mean(r["radius_abs"]) for r in rows),
                attempt_late=mean(r["late_mismatch"] / r["late"] for r in rows if r["late"]))


def check(values):
    """Compare equal-attempt errors with both parallel controls, no best-sign selection."""
    checks = {}
    for mode in ("global", "bottom"):
        gains = [b - a for b, a in zip(values[mode], values["top"], strict=True)]
        without_best = sum(gains) - max(0., max(gains))
        checks[mode] = dict(better=sum(x > 0 for x in gains), worse=sum(x < 0 for x in gains),
                            without_best=without_best,
                            passed=without_best > 0 and mean(gains) >= .1 * mean(values[mode]))
    return checks


def score(groups):
    records = [{role: summarize(g, role) for role in ROLES} for g in groups]
    panels = {name: {role: aggregate(block, role) for role in ROLES}
              for name, block in [("all", records), ("first", records[:4]), ("later", records[4:])]}
    all_rows = panels["all"]
    wrist = check({k: [r[k]["late_mismatch"] / r[k]["late"] for r in records if r[k]["late"]]
                   for k in SCANS})
    radius = check({k: [mean(r[k]["radius_abs"]) for r in records] for k in SCANS})
    top, real, fixed = (all_rows[x] for x in ("top", "desk", "global"))
    size_pass = (all(x["passed"] for x in radius.values()) and top["visible"] >= fixed["visible"]
                 and abs(top["large"] - real["large"]) <= 1)
    wrist_pass = (all(x["passed"] for x in wrist.values())
                  and top["wrist_mismatch"] <= min(all_rows[k]["wrist_mismatch"] for k in SCANS)
                  and abs(top["late_seen"] - real["late_seen"]) <= .05 * real["late"])
    return dict(radius=radius, wrist=wrist, size_pass=size_pass, wrist_pass=wrist_pass,
                panels=panels, by_id={str(i + 51): a for i, a in enumerate(records)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    result = score(load())
    result["files"] = {p.name: digest(p.read_bytes()) for p in
                       (Path(__file__), FILM, Path(residual.__file__))}
    text = json.dumps(result, allow_nan=False, indent=2) + "\n"
    if parser.parse_args().record:
        with RESULTS.open("x") as f:
            f.write(text)
    elif text != RESULTS.read_text():
        raise ValueError("Different score")
    for role, r in result["panels"]["all"].items():
        print(role, round(r["attempt_mae"], 4), r["large"], r["late_mismatch"], r["timing"])


if __name__ == "__main__":
    main()
