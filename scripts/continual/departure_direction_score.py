"""CL1719. Score early camera directions against held-out mechanical and optical outcomes."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import subprocess

from . import departure_direction as model, departure_direction_read as read, desk_impulse, desk_rise

ROOT = Path("artifacts/cl1719_departure_direction")
ARCHIVE = ROOT.parent / "cl1714_repeat_cause/cue.json"
OUT = ROOT / "results.json.gz"
PANELS = {"switch": "cl1652_gap_transfer/carry", "gentle": "cl1668_gentle_return/flex",
          "original": "cl1693_response_trial/erase", "ready": "cl1705_ready_position_trial/prior",
          "plant": "cl1709_plant_switch/prior"}
METHODS = ("two", "three", "stable")


def grades(row, room):
    views = read.replay(read.sim(row))
    hits = row["contacts"]
    target = None
    if len(hits) >= 2:
        h = hits[1]
        target = dict(t=h["time"], first=1000*hits[0]["outgoing"][1],
                      second=1000*h["outgoing"][1], power=h["speed"] > .05 and h["rise"] >= .045)
    return dict(seed=row["seed"], room=room, offer=row["offer"], level=row["level"],
                target=target, views=views)


def reissues(archive, original):
    index = {r["seed"]: r for r in original}
    selected = []
    for r in archive["rows"]:
        if r["actor"] != "prior":
            continue
        seen = index[r["seed"]]
        cue = seen["views"]["native"]["two"]
        i, y, slope = r["cue"]
        assert abs(cue["read"]*30 - i) < 1.e-7
        assert abs(cue["speed"]/1000 - slope) < 1.e-7
        assert abs(cue["y0"]/1000 - y) < 1.e-8
        t = (r["lead_ms"]/1000 + i/30)
        need = r["fixed_time_min"]
        selected.append(dict(seed=r["seed"], room=seen["room"], arm=r["arm"], gain=r["pair_gain"],
                             minimum=1000*need if need is not None else None,
                             target=dict(second=1000*r["vy"], t=t), views=seen["views"]))
    assert len(selected) == 44 and sum(r["gain"] for r in selected) == 19
    return selected


def compare(rows, view, method):
    seen = [(r, r["views"][view].get(method)) for r in rows if r["target"]]
    ready = [(r, a) for r, a in seen if a]
    enough = [(r, a) for r, a in ready if r["target"]["t"] >= a["read"] + .100 - 1.e-9]
    leads = [(r["target"]["t"] - a["read"])*1000 for r, a in ready]
    forecast = [a["speed"] for r, a in enough]
    target = [r["target"]["second"] for r, a in enough]
    first = [r["target"]["first"] for r, a in enough if "first" in r["target"]]
    def err(x, y):
        return mean(abs(v-w) for v, w in zip(x, y, strict=True)) if x else None
    def right(x, y):
        return sum(v*w > 0 for v, w in zip(x, y, strict=True))
    same = [(r["views"]["native"].get("two"), r["target"]["second"]) for r, a in enough]
    ref = [a["speed"] for a, _ in same if a]
    diff = [v for a, v in same if a]
    z = dict(offers=len(rows), targets=len(seen), available=len(ready), timely=len(enough),
             median_ms=median(leads) if leads else None,
             correct=right(forecast, target), mae=err(forecast, target),
             zero=err([0.]*len(target), target), reverse=err([-x for x in forecast], target),
             shared=len(ref), baseline=err(ref, diff), base_correct=right(ref, diff),
             timely_ids=[r["seed"] for r, a in enough])
    if first:
        z.update(first_mae=err(forecast, first), first_correct=right(forecast, first),
                 changed=len(first)-right(first, target))
    if method == "stable":
        z.update(floor_mae=err([a["floor"] for r, a in enough], target),
                 inside=sum(a["band"][0] <= r["target"]["second"] <= a["band"][1] for r, a in enough))
    if rows and "gain" in rows[0]:
        gains = [(r, a) for r, a in enough if r["gain"]]
        def clears(key):
            return sum(a[key]*r["target"]["second"] > 0 and abs(a[key]) >= r["minimum"]
                       for r, a in gains)
        z.update(recovery=len(gains), signs=sum(a["speed"]*r["target"]["second"] > 0 for r, a in gains),
                 distinct=len({r["seed"] for r, a in gains}), reaches=clears("speed"),
                 floor_reaches=clears("floor") if method == "stable" else None)
    return z


def summarize(rows):
    return {view: {key: compare(rows, view, key) for key in METHODS} for view in read.MODES}


def recorded(pins):
    def csv_rows(key):
        path = desk_impulse.DESK + key + ".csv"
        raw = subprocess.check_output(["git", "show", path])
        pins[path] = hashlib.sha256(raw).hexdigest()
        return list(csv.DictReader(raw.decode().splitlines()))
    frames, angles = csv_rows("optical"), csv_rows("readings")
    out = []
    for index in range(51, 59):
        d, q = [[r for r in source if int(r["id"]) == index] for source in (frames, angles)]
        seen = read.replay(read.desk(d, q))
        stamps = [desk_rise.mark(i, r) for i, r in enumerate(d)]
        t2 = desk_rise.labels(stamps, False)[1][0]
        later = [m for m in stamps if m.stamp >= t2 and m.gap is not None][:3]
        assert len(later) == 3 and later[0].stamp == t2
        velocities = [20000*(float(d[b.slot]["dx_r"]) - float(d[a.slot]["dx_r"]))/(b.stamp-a.stamp)
                      for a, b in zip(later, later[1:])]
        for v in seen.values():
            for a in v.values():
                a["leads"] = [t2 - age - a["read"]*1000 for age in (10, 40, 70)]
        out.append(dict(id=index, t2=t2, after=velocities,
                        label_accepted=all(m.kept for m in later[1:]), views=seen))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    paths = [Path(m.__file__) for m in (model, read, desk_impulse, desk_rise)]
    paths += [ARCHIVE, Path(__file__), ROOT / "PROTOCOL.md"]
    panels = {}
    for name, base in PANELS.items():
        rows = panels[name] = []
        for g in range(4):
            path = ROOT.parent / f"{base}-{g}.json.gz"
            paths.append(path)
            groups = json.loads(gzip.decompress(path.read_bytes()))
            rows.extend(grades(r, g) for r in groups)
        assert len(rows) == 28 and sum(r["level"] is None for r in rows) == 4
    pins = {str(p.resolve().relative_to(Path.cwd())): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    views = reissues(json.loads(ARCHIVE.read_bytes()), panels["original"])
    all_rows = sum(panels.values(), [])
    real = recorded(pins)
    cases = {name:[r for r in rows if r["level"] is not None] for name, rows in panels.items()}
    cases["all"] = sum(cases.values(), [])
    cases["hold"] = [r for r in all_rows if r["level"] is None]
    cases["weak"] = [r for r in cases["all"] if r["level"] < .7]
    cases["lively"] = [r for r in cases["all"] if r["level"] > .7]
    cases["power"] = [r for r in cases["all"] if r["target"] and r["target"]["power"]]
    cases["no_power"] = [r for r in cases["all"] if r["target"] and not r["target"]["power"]]
    cases["reissues"] = views
    summary = {name: summarize(rows) for name, rows in cases.items()}
    omissions = {seed: compare([r for r in views if r["seed"] != seed], "native", "stable")
                 for seed in sorted({r["seed"] for r in views})}
    result = dict(pins=pins, desk=real, films=panels, assignments=views, summary=summary, omissions=omissions)
    blob = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
    if parser.parse_args().record:
        with OUT.open("xb") as f:
            f.write(gzip.compress(blob, mtime=0))
    elif gzip.decompress(OUT.read_bytes()) != blob:
        raise ValueError("Archive differs")
    for name in ("reissues", "all"):
        print(name, {k: {z: y for z, y in x.items() if z != "timely_ids"}
                     for k, x in summary[name]["native"].items()})


if __name__ == "__main__":
    main()
