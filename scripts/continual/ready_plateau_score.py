"""CL1753 public timing audit, numeric examples and independent mechanical checks."""
import csv
import gzip
from hashlib import sha256
import io
import json
from math import floor, radians
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import ready_plateau as tool

ROOT = Path("artifacts/cl1753_ready_plateau")
GIT = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91"
METHODS = ("exact", "one_count", "short_60", "near_60", "fixed_40")
CODE = ("bouncing/practice.py", "bouncing/attempt.py", "bouncing/ready.py",
        "bouncing/sandbox_stream.py", "bouncing/desk.py", "bouncing/ready_views.py",
        "continual/bounce_scene.py", "continual/bounce_perspective.py")


def example():
    """An engineered pause with five-axis measurements and a visible reversal."""
    out = dict(version=3, summary=dict(demo=False), active=100., survey=dict(blade=[320., 300., 76.]),
               exchanges=[], marks=[], samples=[], table_transforms=[], table_processing=[])
    orig = [0.]*5
    goal = [0., -4*tool.TICK, -4*tool.TICK, -4*tool.TICK, 0.]
    for i in range(11):
        read = 100+i/30
        stamp = read-.01
        enc = [v*min(1, i/2) for v in goal]
        out["exchanges"].append(dict(sampled=read, q=enc, issued=goal, ref=orig if i == 0 else goal))
        out["samples"].append(dict(stamp=stamp, sampled=read))
        out["marks"].append([[320., float((300, 300, 296, 292, 290, 290, 290, 288, 286, 288, 290)[i])],
                             None, None])
        out["table_processing"].append([stamp, stamp+.003, True])
        out["table_transforms"].append([stamp, [[1, 0, 0], [0, 1, 0]]])
    return out


def sensitivity():
    rng = random.Random(175300)
    report = {}
    for label in ("static", "swing", "moving", "registered", "missing"):
        stats = []
        for i in range(201):
            d = example()
            for j, mark in enumerate(d["marks"]):
                move = 2*max(0., (j-6)/4)
                if label != "swing":
                    mark[0][1] = 290.
                if label == "moving":
                    mark[0][1] += move
                if label == "registered":
                    d["table_transforms"][j][1][1][2] = -move
                if i:
                    mark[0][1] += rng.uniform(-.5, .5)
                if label == "missing" and j % 2:
                    mark[0] = None
            r = tool.inspect(d)["exact"]
            stats.append(r)
        cases = [r for r in stats[1:] if r]
        report[label] = dict(clean=stats[0], observed=len(cases))
        if cases:
            for key in ("vertical_mm", "half_pixel_mm", "return_mm", "map_px"):
                values = [r[key] for r in cases]
                report[label][key] = [min(values), median(values), max(values)]
    return report


def audit(pins):
    def public(path):
        key = f"{GIT}:{path}"
        data = subprocess.check_output(["git", "show", key])
        pins[key] = sha256(data).hexdigest()
        return data.decode()

    for item in CODE:
        public("scripts/"+item)
    def table(name):
        return list(csv.DictReader(io.StringIO(public("artifacts/real_bouncing/desk65/"+name+".csv"))))

    rows, marks = table("readings"), table("optical")
    out = []
    for key in range(51, 59):
        pts = [r for r in rows if int(r["id"]) == key]
        def feature(r, name):
            return tuple(radians(float(r[f"{name}_{j}_deg"])) for j in ("shoulder", "elbow", "wrist"))
        reads = []
        for i, r in enumerate(pts):
            # Optimistic only. No pan/roll, no substitution exclusions, no real centers.
            old = feature(pts[i-1], "cmd") if i else (0.,)*3
            reads.append((float(r["read_ms"])/1000, feature(r, "enc"), old, feature(r, "cmd"), True))
        frames = [(float(f["frame_ms"])/1000, (0, 0) if int(f["face"]) else None, None)
                  for f in marks if int(f["id"]) == key]
        result = {}
        # Widen the one-count comparison only for .01 degree rounding in Desk 65.
        for label, tol in (("pitch", 0.), ("near", radians(.10))):
            runs = list(tool.pauses(reads, tol))
            result[label] = dict(longest_ms=max([0.]+[1000*(b-a) for a, b, _ in runs]),
                                 coverage=bool(tool.select(runs, frames, 0., .1)),
                                 short_60=bool(tool.select(runs, frames)),
                                 fixed_40=bool(tool.select(runs, frames, .04, .04)))
        out.append(dict(attempt=key, **result))
    return out


def convert(rec, stop):
    """Public numeric subset, through expiry. The simulator records five angles in degrees."""
    t = rec["trace"][16:16+stop+1]
    start = next((v["obs"]["now"] for v in t if v["started"]), None)
    if start is None:
        return None
    held = [m["face"][2] for m in rec["detections"] if m["face"] and m["gate"]["read"] < 0]
    survey = [320., 300., median(held[:5])]
    out = dict(version=3, summary=dict(demo=False), active=100+start, survey=dict(blade=survey),
               exchanges=[], marks=[], samples=[])
    last = [radians(x) for x in t[0]["issued"]]
    for r in t:
        q = [floor(radians(x)/tool.TICK+.5)*tool.TICK for x in r["measured"]]
        assert max(abs(radians(a)-b) for a, b in zip(r["encoder"], q[1:4])) < 1e-9
        read = 100+r["obs"]["now"]
        issued = [radians(x) for x in r["issued"]]
        out["exchanges"].append(dict(sampled=read, q=q, ref=last, issued=issued))
        last = issued
        for stamp, face in r["obs"]["frames"]:
            out["samples"].append(dict(stamp=100+stamp, sampled=read))
            out["marks"].append([face[:2] if face else None, None, None])
    return out


def mechanical(simulate, film, rec, clock):
    import numpy as np

    nominal = convert(rec, film["stop"])
    if nominal is None:
        return None
    res = tool.inspect(nominal)
    p = film["params"]
    x = simulate(p, film["tape"], "base", trace=True)
    stamps = np.array(clock)
    readings = rec["trace"][16:]
    np.testing.assert_allclose(x[:-1:20, :5], [t["measured"] for t in readings], atol=1e-8, rtol=0)
    time = p[107]/30+np.arange(len(x))/600
    for k in METHODS:
        r = res[k]
        if r is None:
            continue
        t = (nominal["active"]-100)+np.array(r["face_ms"])/1000
        sel = np.abs(t[:, None]-stamps[:, 0]).argmin(1)
        np.testing.assert_allclose(t, stamps[sel, 0], atol=1e-9, rtol=0)
        a, b = np.moveaxis(stamps[sel, 2:4], 1, 0)
        assert np.min(a) > time[0] and np.max(b) < time[-1]
        begin, end = [nominal["active"]-100+r[tag]/1000 for tag in ("start_ms", "end_ms")]
        r["outside"] = int(((a < begin-1e-9) | (b > end+1e-9)).sum())
        r["age_ms"] = [float(1000*(t-b).min()), float(1000*(t-a).max())]
        height = np.interp(np.linspace(a, b, 21), time, x[:, 7]).mean(0)
        r["true_vertical_mm"] = float(np.ptp(height))
        r["fixed_vertical_mm"] = float(np.ptp(np.interp(t-.04, time, x[:, 7])))
    return res


def summary(rows):
    output = {}
    for k in METHODS:
        cases = [r["measured"][k] for r in rows if r["measured"] and r["measured"][k]]
        c = output[k] = dict(n=len(cases), outside=sum(r["outside"] > 0 for r in cases))
        if cases:
            c.update(median_marks=median(r["marks"] for r in cases),
                     median_range=median(r["vertical_mm"] for r in cases),
                     three_marks=sum(r["return_mm"] is not None for r in cases))
            for method in ("true", "fixed"):
                errors = [abs(r["vertical_mm"]-r[method+"_vertical_mm"]) for r in cases]
                c[method] = dict(median=median(errors), maximum=max(errors),
                                 above_one=sum(e > 1 for e in errors))
    return output


def run():
    from . import between_reads as sim, between_reads_hold as hold, repeat_cause, sliding_impact

    files = [Path(__file__), Path(tool.__file__), ROOT/"PROTOCOL.md", ROOT/"AGE.md", sim.ARCHIVE, Path(sim.__file__),
             Path(hold.__file__), Path(sliding_impact.__file__), sliding_impact.CONTACT, sliding_impact.sim.CPP]
    pins = {}
    desk = audit(pins)
    rows = []
    with sim.runtime() as simulate:
        for roster, archive in sim.load_archive().items():
            for g in range(4):
                for player in ("prior", "both"):
                    path = hold.trace_file(roster, player, g)
                    cost = path.with_name(f"cost-{player}-{g}.json")
                    files.extend((path, cost))
                    trials = json.loads(gzip.decompress(path.read_bytes()))
                    clocks = json.loads(cost.read_bytes())["receipts"]
                    for j, rec in enumerate(trials[:6]):
                        film = archive[6*g+j][player]["film"]
                        assert film["seed"] == rec["seed"]
                        result = mechanical(simulate, film, rec, clocks[j])
                        rows.append(dict(roster=roster, group=g, seed=rec["seed"], role=player,
                                         measured=result))
    pins.update(repeat_cause.pins(files))
    aggregate = {k: summary([r for r in rows if r["roster"] == k]) for k in ("1736", "1737")}
    report = dict(summary=aggregate, rows=rows, desk=desk, sensitivity=sensitivity(),
                  cpu=sim.cpu(), pins=pins)
    with (ROOT/"results.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))
    print(aggregate, desk, report["cpu"])



PACKAGE = ROOT/"ready-plateau.zip"


def bundle(create):
    def encoded(data):
        return (json.dumps(data, allow_nan=False, separators=(",", ":"))+"\n").encode()
    raw = ROOT.parent/"cl1737_timing_transfer/prior-0.json.gz"
    rec = json.loads(gzip.decompress(raw.read_bytes()))[0]
    assert rec["seed"] == 173701
    stop = next(i for i, t in enumerate(rec["trace"][16:]) if t["stopped"])
    files = {"ready_plateau.py": Path(tool.__file__).read_bytes(),
             "START.md": (ROOT/"START.md").read_bytes(),
             "example.json": encoded(example()), "simulated.json": encoded(convert(rec, stop))}
    if create:
        with ZipFile(PACKAGE, "x") as zipfile:
            for name, blob in files.items():
                entry = ZipInfo(name)
                entry.external_attr = 0o100644 << 16
                zipfile.writestr(entry, blob, compress_type=ZIP_DEFLATED)
    with ZipFile(PACKAGE) as zipfile, tempfile.TemporaryDirectory() as tmp:
        assert {k: zipfile.read(k) for k in zipfile.namelist()} == files
        zipfile.extractall(tmp)
        def invoke(*args):
            r = subprocess.run([sys.executable, "-I", "-B", "ready_plateau.py", *args],
                               cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            assert not r.stderr
            return r
        r = invoke(".", "--json")
        out = [tool.inspect(json.loads(files[k])) for k in ("example.json", "simulated.json")]
        assert r.returncode == 0 and json.loads(r.stdout)["drops"] == out
        for i, name in enumerate(("example.json", "simulated.json")):
            r = invoke(name)
            assert r.returncode == 0
            assert r.stdout.decode().splitlines() == [tool.NOTICE, *tool.explain(1, out[i])]
        files["private-name.json"] = b'{"should not reappear"'
        (Path(tmp)/"private-name.json").write_bytes(files["private-name.json"])
        r = invoke(".")
        assert r.returncode == 1 and b"private-name" not in r.stdout and b"reappear" not in r.stdout
        assert {p.name: p.read_bytes() for p in Path(tmp).iterdir()} == files
    print("Verified isolated archive and read-only examples")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    if not options.verify:
        run()
    bundle(not options.verify)
