"""CL1844. Evaluator-only accounting for speed, clearance and camera opportunities."""
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from . import bounce_effect_screen as screen, ready_phase_audit_score as optical
from .bounce_effect_screen import ROOT, films, pair, action, base, motor

PLAN = ROOT/"AUDIT.md"
LOCK = "11931fa8c954cc81a3e29df41c13ada10ff577a8ccb4db7abbda039c776ac11b"


def source():
    text = pair.probe()
    # Preserve all physical operations. Two auxiliary contact fields are repurposed.
    edits = {
        "double* hits,int limit)": "double* hits,int limit,double* path)",
        "double* out){": "double* out,double* path){",
        "out+i*7*limit,limit);": "out+i*7*limit,limit,path+i*len*22*2);",
        "double gap=dot(rel,n)-.026;": """
            double gap=dot(rel,n)-.026;
            int row=2*(22*j+k-1);
            path[row]=(s.at+j+f)*(1./30);
            path[row+1]=gap;
        """,
        "double approach=dot(v,n)-lift;": """
                double incoming=-dot(v,n);
                double approach=dot(v,n)-lift;
        """,
        "hit[5]=off[1]; hit[6]=v[1];": "hit[5]=incoming; hit[6]=dot(v,n);",
    }
    for old, new in edits.items():
        assert text.count(old) == 1
        text = text.replace(old, new)
    return text


@contextmanager
def runtime():
    with TemporaryDirectory() as directory:
        lib = Path(directory)/"gap.so"
        subprocess.run(["c++", "-O3", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC",
                        "-x", "c++", "-", "-o", str(lib)], input=source(), text=True, check=True)
        sim = ct.CDLL(str(lib)).impact
        vec = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        sim.argtypes = [vec, vec, ct.c_int, ct.c_int, ct.c_int, vec, vec]
        sim.restype = None

        def evaluate(p, tape):
            # CL1840 used a constant material with zero damping and mass term.
            config = np.r_[p, 0., 0.]
            u = np.ascontiguousarray(tape, dtype=np.float64)
            if config.shape != (144,) or u.ndim != 3 or u.shape[2] != 5:
                raise ValueError("Invalid film or tape")
            n, length = u.shape[:2]
            hits = np.zeros((n, 16, 7))
            paths = np.zeros((n, length*22, 2))
            sim(config, u, n, length, 16, hits, paths)
            valid = hits[:, :, 3] > 0
            prediction = config[109]*hits[:, :, 5]+(1+config[109])*hits[:, :, 0]
            np.testing.assert_allclose(prediction[valid], hits[:, :, 6][valid], atol=1.e-10, rtol=0.)
            return hits, paths
        yield evaluate


def window_mean(path, lo, hi):
    """Exact time average for the linearly interpolated substep series."""
    t, gap = path[path[:, 0] > 0].T
    if not (t[0] <= lo <= hi <= t[-1]) or not np.all(np.diff(t) > 0):
        raise ValueError("Exposure outside recorded monotonic interval")
    if lo == hi:
        return float(np.interp(lo, t, gap))
    clock = np.r_[lo, t[(t > lo) & (t < hi)], hi]
    y = np.interp(clock, t, gap)
    return np.diff(clock)@((y[1:]+y[:-1])/2)/(hi-lo)


def camera(row, cost, hits, paths):
    marks = row["detections"]
    scale = 20./optical.held_radius(marks)
    schedule = {t: (lo, hi) for t, _, lo, hi in cost["receipts"][0]}
    start = hits[:, 1, 3].max()
    end = hits[:, 2, 3].min()
    frames = []
    for mark in marks:
        t, read = mark["gate"]["stamp"], mark["gate"]["read"]
        lo, hi = schedule[t]
        ball, face = mark["ball"], mark["face"]
        if not (start < lo <= hi <= t <= read < end) or not ball or not face:
            continue
        mm = (face[1]-ball[1])*scale-26
        gap = [1000*window_mean(path, lo, hi) for path in paths]
        frames.append(dict(lo=lo, hi=hi, stamp=t, read=read, gap=gap,
                           lead_ms=1000*(end-read), apparent=mm))
    return frames


def physics(hits, path, material, end):
    a, b = hits[1:3]
    if not 0 < a[3] < b[3] < end:
        return
    t, y = path.T
    peak = y[(a[3] < t) & (t < b[3])].max()
    return dict(peak=peak*1000, height=1000*(b[4]-a[4]),
                first=1000*a[1], second=1000*b[1], approach=1000*b[5], blade=1000*b[0],
                incoming_term=1000*material*b[5], blade_term=1000*(1+material)*b[0],
                departure=1000*b[6], duration_ms=1000*(b[3]-a[3]))


def one(item, params, files, simulate):
    panel, i = item["panel"], item["index"]
    row = action.read(panel, i, files)
    path = action.sessions.source(panel, i, "reset")
    cost = path.with_name("cost-"+path.name.removesuffix(".gz"))
    files.append(cost)
    e = films.build(panel, i, row, params)
    p, = e["p"]
    assert tuple(e["setup"]) == (p[109], 0., 0.)
    start, stop = e["r"]["start"], e["stop"]
    u = np.repeat(e["tape"][None], len(motor.ROLES), axis=0)
    for j, name in enumerate(motor.ROLES):
        u[j, start-1:stop, 1:4] = item["trials"][name]["pitch"]
        u[j, stop:, 1:4] = u[j, stop-1, 1:4]
    np.testing.assert_array_equal(u[0], e["tape"])
    pair.common.validate(e, u)
    offsets = []
    for k in range(-6, 7):
        hits, paths = simulate(pair.fit.timing.desynchronize(p, k), u)
        for mm, key in ((45, "phases"), (50, "high_phases")):
            np.testing.assert_array_equal(pair.run.fit.prev.count(hits, e["deadline"], mm),
                                          [item["trials"][name][key][k+6] for name in motor.ROLES])
        if k == 0:
            np.testing.assert_allclose(hits[:, :, :5], [item["trials"][name]["contacts"] for name in motor.ROLES],
                                       rtol=0., atol=1.e-9)
            frames = camera(row, json.loads(cost.read_bytes()), hits[:2], paths[:2])
        offsets.append({key: physics(h, path, p[109], e["deadline"]) for key, h, path in
                        zip(motor.ROLES, hits, paths, strict=True)})
    return dict(seed=item["seed"], group=item["group"], offsets=offsets, frames=frames)


def exposure_stats(rows):
    visible = [r for r in rows if r["frames"]]
    frames = [f for r in visible for f in r["frames"]]
    peak = np.array([np.max([f["gap"] for f in r["frames"]], axis=0) for r in visible])
    error = np.array([f["apparent"]-f["gap"][0] for f in frames])
    reads = [set(f["read"] for f in r["frames"]) for r in rows]
    leads = [max((f["lead_ms"] for f in r["frames"]), default=-1.) for r in rows]
    return dict(offers=len(visible), frames=len(frames), reads=sum(map(len, reads)),
                multi_read=sum(len(x) >= 2 for x in reads),
                lead_counts=[sum(t >= k*1000/30 for t in leads) for k in range(4)],
                mean_peak=peak.mean(0), higher=(peak[:, 1] > peak[:, 0]+1.e-6).sum(),
                median_change=np.median(peak[:, 1]-peak[:, 0]),
                physical_median_abs_change=np.median(np.abs(peak[:, 1]-peak[:, 0])),
                ordinary_median_error=np.median(error), ordinary_median_abs_error=np.median(np.abs(error)))


def comparison(rows, reference):
    result = {}
    for key in rows[0]["offsets"][6]["response"]:
        delta = []
        for row in rows:
            grid = row["offsets"]
            delta.append([z["response"][key]-z[reference][key]
                          if z["response"] and z[reference] else np.nan for z in grid])
        a = np.array(delta)
        y = a[:, 6]
        pair = np.array([[r["offsets"][6][name][key] for name in (reference, "response")] for r in rows])
        result[key] = dict(mean=pair.mean(0), median_change=np.median(y),
                           up=(y > 1.e-6).sum(), down=(y < -1.e-6).sum(),
                           complete=np.isfinite(a).all(1).sum(),
                           always_up=(a > 1.e-6).all(1).sum(), always_down=(a < -1.e-6).all(1).sum())
    return result


def main():
    assert sha256(PLAN.read_bytes()).hexdigest() == LOCK
    src = ROOT/"results.json.gz"
    results = pair.read(src)
    assert results["decision"]["route"] == "stop"
    assert films.src.pins(list(map(Path, results["pins"]))) == results["pins"]
    files = [src, PLAN, Path(__file__), Path(optical.__file__), *map(Path, results["pins"])]
    cases = {name: films.records(name, files)[0] for name in films.SIZE}
    selected = results["contrasts"]["ordinary"]["exact"]["seeds"]
    with runtime() as simulate:
        rows = [one(item, cases[item["panel"]][item["index"]], files, simulate)
                for item in results["rows"] if item["seed"] in selected]
    assert [r["seed"] for r in rows] == selected
    summary = {name: comparison(rows, name) for name in motor.ROLES if name != "response"}
    timing = exposure_stats(rows)
    print(timing, summary["ordinary"], flush=True)
    base.write(ROOT/"audit.json.gz", dict(rows=rows, contrasts=summary, timing=timing,
               pins=films.src.pins(files), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
