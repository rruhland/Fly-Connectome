"""CL1494. Offline test of redistributing a fixed sum of pitch commands over a flight."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import resource

import numpy as np

from . import motion_quality as motion
from . import spin_ambiguity as history

ROOT = Path("artifacts/cl1494_motion_alternative")
STEP = 360.0 / 4096
BATCH, EPOCHS = 64, 8
DIRECTIONS = np.array([[1, 1, 1], [1, -1, 0], [1, 0, -1], [0, 1, -1]])


def cpu_time():
    return sum(r.ru_utime + r.ru_stime for r in
               map(resource.getrusage, (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)))


def interval(base, direction, low, high):
    """Intersection of bounds for a scalar change along each signed unit direction."""
    d = direction[:, None, :]
    a = (low-base)*d
    b = (high-base)*d
    return (np.where(d, np.minimum(a, b), -1000).max(2),
            np.where(d, np.maximum(a, b), 1000).min(2))


def project(base, origin, cut, stop, direction, requested):
    """Keep the last active position fixed. Reject a pulse if braking fails."""
    assert 2 <= cut < stop < base.shape[1]
    x = base[:, cut-2:stop, 1:4]
    lo, hi = np.maximum(-34, origin[1:4]-34), np.minimum(34, origin[1:4]+34)
    a, b = interval(x[:, 2:], direction, lo, hi)
    va, vb = interval(np.diff(x, axis=1)[:, 1:], direction, -8, 8)
    aa, ab = interval(np.diff(x, n=2, axis=1), direction, -8, 8)
    a[:, -1] = b[:, -1] = 0
    # Backwards viability for the position and speed bounds.
    for j in range(stop-cut-2, -1, -1):
        a[:, j] = np.maximum(a[:, j], a[:, j+1]-vb[:, j+1])
        b[:, j] = np.minimum(b[:, j], b[:, j+1]-va[:, j+1])
    position = speed = np.zeros(len(base), int)
    feasible = np.ones(len(base), bool)
    shift = np.empty_like(a)
    for j in range(stop-cut):
        lower = np.maximum(np.maximum(a[:, j]-position, va[:, j]), speed+aa[:, j])
        upper = np.minimum(np.minimum(b[:, j]-position, vb[:, j]), speed+ab[:, j])
        feasible &= lower <= upper
        speed = np.clip(requested[:, j]-position, lower, upper)
        position = shift[:, j] = position+speed
    shift[~feasible] = 0
    out = base.copy()
    out[:, cut:stop, 1:4] += shift[:, :, None]*direction[:, None]
    return out


def propose(rng, elite, origin, cut, stop, exchange):
    """An integer pulse over a random part of the remaining flight."""
    n = BATCH-len(elite)
    start = rng.integers(cut, stop-1, (n, 1))
    span = rng.integers(3, 18, (n, 1))
    amplitude = rng.integers(2, 25, (n, 1))*rng.choice([-1, 1], (n, 1))
    phase = (np.arange(cut, stop)-start+1)/span
    pulse = np.rint(amplitude*np.sin(np.pi*np.clip(phase, 0, 1))**2).astype(int)
    parents = elite[rng.integers(0, len(elite), n)]
    pair = rng.integers(1, 4, n)
    direction = DIRECTIONS[pair if exchange else np.zeros(n, int)]
    children = project(parents, origin, cut, stop, direction, pulse)
    return np.concatenate((elite, children))


def conditions(row, original):
    p = np.array(row["params"])
    for blend in (0., .2):
        for change in (0, -1, 1):
            q = p.copy()
            q[-4] += change
            q[31:58] += blend*(original-p[31:58])
            yield q


def rank(outcomes, u, start, stop):
    runs = np.stack([history.runs(h) for h in outcomes])
    # Reward safety margins of earned hits, penalize jerky command changes.
    z = np.stack(outcomes)[:, :, 1:]
    earned = np.arange(z.shape[2]) < runs[:, :, None]
    margin = (np.minimum(z[..., 1]/.09, 1) - .5*z[..., 2]/.076)*earned
    quality = (margin.sum(2)/np.maximum(1, runs)).mean(0)
    jerk = np.diff(u[:, start-1:stop+1], n=3, axis=1)
    rough = np.mean(jerk**2, axis=(1, 2))
    return np.lexsort((np.arange(len(u)), .01*rough-quality, -runs.mean(0), -runs.min(0)))


def search(sim, row, params, cut, initial, stage):
    stop, start = row["length"], row["lock"]
    if cut is None or cut+1 >= stop:
        return initial, 1
    origin = params[0][110:115].astype(int)
    rng = np.random.default_rng(14940000+row["seed"]+1000000*(stage != "first"))
    elite = initial[None]
    seen = set()
    for _ in range(EPOCHS):
        u = propose(rng, elite, origin, cut, stop, stage == "exchange")
        # Simulate each different action within a batch once.
        keys = [x.tobytes() for x in u[:, cut:stop, 1:4].astype(np.int8)]
        seen.update(keys)
        ids = list(dict.fromkeys(keys))
        u = u[[keys.index(k) for k in ids]]
        check(u, initial, origin, cut, stop, stage == "exchange")
        hits = [sim(p, u) for p in params[:3]]
        elite = u[rank(hits, u, start, stop)[:8]]
    return elite[0], len(seen)


def check(u, base, origin, cut, stop, exchange):
    assert np.all(u[:, :cut] == base[:cut]) and np.all(u[:, stop-1:] == base[stop-1:])
    assert np.all(u[:, :, ::4] == base[:, ::4])
    assert np.abs(u).max() <= 34 and np.abs(u-origin).max() <= 34
    assert np.abs(np.diff(u, axis=1)).max() <= 8
    assert np.abs(np.diff(u[:, cut-2:, 1:4], axis=1, n=2)).max() <= 8
    residual = u[:, :, 1:4]-base[:, 1:4]
    if exchange:
        assert np.all(residual.sum(2) == 0)
    else:
        assert np.all(np.ptp(residual, axis=2) == 0)


def measured(p, tape):
    """CL1277 30 Hz arm including the recurring shoulder reversal perturbation."""
    origin = p[110:115]
    gains = p[31:58].reshape(3, 9)
    wave = p[58:106].reshape(12, 4)
    delta = np.diff(tape, axis=0, prepend=origin[None])
    q = np.empty((len(tape)+1, 5))
    q[0] = origin*STEP
    for i in (0, 4):
        for j, u in enumerate(tape):
            q[j+1, i] = q[j, i]+.65*(STEP*u[i]-q[j, i])
    for i, g in enumerate(gains, 1):
        kernel = np.diff(g, prepend=0)
        changes = np.convolve(tape[:, i]-origin[i], kernel)[:len(tape)]
        q[0, i] = origin[i]*g[-1]*STEP
        q[1:, i] = q[0, i]+STEP*(.04*changes+.96*np.r_[0., changes[:-1]])
    onset = -100.
    travel = 0.
    for j, d in enumerate(delta[:, 1]):
        if d*travel <= 0:
            if abs(travel) >= 4 and (j+.21-onset)*1000/30 >= wave[-1, 0]:
                onset = j+.21
                age = (np.arange(j+1, len(q))-onset)*1000/30
                for i in (1, 2, 3):
                    q[j+1:, i] += p[106]*np.sign(travel)*np.interp(age, wave[:, 0], wave[:, i])
            travel = 0.
        travel += d
    return q


def monitor(p, tape, start, stop):
    # q[j] is measured before command j. Pair each command with its next read.
    tape = np.pad(tape, ((0, max(0, stop+15-len(tape))), (0, 0)), mode="edge")
    q = measured(p, tape)
    result = {}
    for name, x in (("issued", STEP*tape[start-1:stop]), ("measured", q[start:stop+1])):
        scores = motion.score(np.arange(len(x))/30, x, motion.AXES)
        result[name] = {k: scores["arm"][k] for k in ("reversals", "speed", "jerk_per_speed", "path_deg")}
        result[name]["axis_turns"] = [scores[a]["reversals"] for a in motion.AXES]
    result["hold_deg"] = float(np.linalg.norm(np.diff(q[stop:stop+16], axis=0), axis=1).sum())
    return result


def evaluate(sim, row, trace, original):
    cut = history.revisions(trace).get("revision1")
    baseline = np.array(row["commands"][0])
    stop, start = row["length"], row["lock"]
    params = list(conditions(row, original))
    p = params[0]
    np.testing.assert_allclose(baseline*STEP, [t["issued"] for t in trace], atol=1e-10, rtol=0)
    actual = np.array([t["measured"] for t in trace])
    qerr = float(np.max(abs(measured(p, baseline)[:-1]-actual)))
    assert qerr < 1e-8, (row["seed"], qerr)
    if cut is not None:
        assert cut+p[107] > 30*row["checks"][0][0][3]
    record = dict(seed=row["seed"], offer=row["offer"], level=row["level"], cut=cut,
                  start=start, stop=stop, error=qerr, options={})
    candidates = {"archived": (baseline, 1)}
    for key in ("first", "common", "exchange"):
        initial = baseline if key == "first" else candidates["first"][0]
        candidates[key] = search(sim, row, params, cut, initial, key)
    u = np.array([a for a, _ in candidates.values()])
    results = [sim(x, u) for x in params]
    for h in results:
        # First rise can depend on subsequent motion. The impact itself must match.
        assert np.all(h[:, 0][:, [0, 2, 3, 4]] == h[0, 0, [0, 2, 3, 4]])
    runs = np.array([history.runs(h) for h in results])
    for i, (k, (commands, n)) in enumerate(candidates.items()):
        out = results[0][i]
        record["options"][k] = dict(unique=n, pitch=commands[start:stop, 1:4].tolist(),
              runs=runs[:, i].tolist(), hits=out[out[:, 3]>0].tolist(),
              motion=monitor(p, commands, start, stop))
    return record


def summary(rows):
    stats = {}
    for name in rows[0]["options"]:
        values = [r["options"][name] for r in rows]
        runs = np.array([v["runs"] for v in values])
        stat = dict(median_unique=float(np.median([v["unique"] for v in values])),
                    hold_deg=float(np.median([v["motion"]["hold_deg"] for v in values])))
        for key, idx in (("factual", 1), ("spins", 3), ("robust", 6)):
            n = runs[:, :idx].min(1)
            def contrast(ref):
                before = np.array([min(r["options"][ref]["runs"][:idx]) for r in rows])
                return dict(gain=int(np.maximum(0, n-before).sum()), loss=int(np.maximum(0, before-n).sum()),
                            paired_gain=int(((n >= 2) & (before < 2)).sum()),
                            paired_loss=int(((n < 2) & (before >= 2)).sum()))
            stat[key] = dict(hits=int(n.sum()), reached=[int((n >= i).sum()) for i in (1, 2, 3, 4, 8)],
                             first=n[[r["offer"] == 0 for r in rows]].tolist(),
                             vs_archived=contrast("archived"), vs_common=contrast("common"))
        for signal in ("issued", "measured"):
            m = [v["motion"][signal] for v in values]
            stat[signal] = {k: float(np.median([x[k] for x in m])) for k in ("speed", "jerk_per_speed")}
            stat[signal]["reversals"] = sum(x["reversals"] for x in m)
            stat[signal]["axis_turns"] = np.sum([x["axis_turns"] for x in m], axis=0).tolist()
        stats[name] = stat
    return stats


def main():
    from . import sliding_impact as fork
    fit = json.loads(fork.sim.FIT.read_text())["fits"]
    files = {Path(__file__), Path(history.__file__), Path(motion.__file__), ROOT/"PROTOCOL.md",
             Path(fork.__file__), fork.sim.CPP, fork.sim.FIT, fork.CONTACT}
    data = {}
    with fork.runtime() as sim:
        for panel, directory in history.PATHS.items():
            path = history.ROOT/f"{panel}.json"
            files.add(path)
            source = json.loads(path.read_text())["rows"]
            assert len(source) == 32
            audit = fork.verify(sim, source)
            traces = {}
            for g in range(4):
                path = ROOT.parent/directory/f"vision/local/part-{g}.json.gz"
                files.add(path)
                with gzip.open(path) as f:
                    traces.update({r["seed"]: r["trace"] for r in json.load(f)[:8]})
            rows = []
            for r in source:
                order = [1, 0, 2] if r["group"]%2 else [0, 1, 2]
                coeff = np.array(fit["elbow"])[order].ravel()
                np.testing.assert_allclose(r["params"][31:58], coeff, atol=1e-10, rtol=0)
                original = np.array(fit["original"])[order].ravel()
                rows.append(evaluate(sim, r, traces[r["seed"]][r["cut"]:], original))
                if len(rows)%8 == 0:
                    print(panel, len(rows), cpu_time(), flush=True)
            stats = summary(rows)
            data[panel] = dict(audit=audit, stats=stats, rows=rows)
            for k, s in stats.items():
                print(k, s["factual"]["reached"], s["robust"]["reached"], flush=True)
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    result = dict(data=data, pins=pins, cpu=cpu_time())
    (ROOT/"results.json").write_text(json.dumps(result, allow_nan=False)+"\n")
    print(result["cpu"])


if __name__ == "__main__":
    main()
