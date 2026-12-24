"""CL839. Exploratory comparison of a motion association and a changed command."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
from time import process_time

import numpy as np

from . import native_residual_priors as native

ROOT = Path("artifacts/cl839_excess_motion")
PANEL = ROOT.parent / "cl834_crossed_desk"
FILTERS = ROOT.parent / "cl758_table_tool/prior.json"
REPLAY = Path("scripts/continual/matched_rebound.cjs")
STEP = native.stream.TICK
# Limits on absolute reference and change per delivered command in encoder counts.
BOUND, RATE = int(3 / STEP), 8
SCORES = ("current", "opposite", "omit", "command_acceleration")
TARGETS = ("acceleration", "excess", "jerk")


def examples(motion, size):
    """Each label uses 'size' completed intervals. Never span a table point reset."""
    x = motion.design
    v = motion.response + x[:, :, 6]
    a = np.diff(v, axis=0, prepend=x[:1, :, 6])
    j = np.diff(a, axis=0, prepend=np.zeros_like(a[:1]))
    windows = np.lib.stride_tricks.sliding_window_view
    d = windows(v, size, axis=0)
    labels = np.stack(((windows(a, size, axis=0) ** 2).sum(-1),
                       abs(d).sum(-1) - abs(d.sum(-1)),
                       (windows(j, size, axis=0) ** 2).sum(-1)), axis=-1)
    # Issued change now and two earlier ones, previous goal minus current angle,
    # and two completed angle changes. All in native maximum changes per tick.
    features = x[:len(d), :, [0, 1, 2, 5, 6, 7]]
    use = np.linalg.norm(features, axis=2) > 1e-4
    return features[use], labels[use]


def pool(parts):
    return tuple(np.concatenate(items) for items in zip(*parts, strict=True))


def table(game):
    return pool(examples(native.point(p), 6) for p in game["points"])


def design(x):
    i, j = np.triu_indices(6)
    return x[:, i] * x[:, j]


def fit(x, y):
    a = design(x)
    return np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ y)


def correlation(x, y):
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    return (x * y).mean(0) / x.std(0) / y.std(0)


def compare(source, destination):
    x, y = destination
    w = fit(*source)
    train, labels = source
    hide = np.array([0., 1., 1., 1., 1., 1.])
    opposite = x.copy()
    opposite[:, 0] *= -1
    preds = (design(x) @ w, design(opposite) @ w,
             design(x * hide) @ fit(train * hide, labels), (x[:, :1] - x[:, 1:2]) ** 2)
    return {name: dict(zip(TARGETS, correlation(p, y).tolist(), strict=True))
            for name, p in zip(SCORES, preds, strict=True)}


def associations(donors, held, drops):
    rows = []
    for i, (parent, child, (first, _, _, both)) in enumerate(drops):
        later = table(held[i % len(held)])
        rows.append(dict(parent=parent, child=child, donor=i, held=i % len(held),
                         table_desk=compare(donors[i], examples(native.desk(first), 3)),
                         desk_table=compare(examples(native.desk(both), 3), later),
                         table_table=compare(donors[i], later)))
    scores = {}
    for stage in ("table_desk", "desk_table", "table_table"):
        scores[stage] = {}
        for label in TARGETS:
            v = np.array([[r[stage][s][label] for s in SCORES] for r in rows])
            scores[stage][label] = dict(
                mean=dict(zip(SCORES, v.mean(0).tolist(), strict=True)),
                wins=dict(zip(SCORES[1:], (v[:, :1] > v[:, 1:]).sum(0).tolist(), strict=True)))
    return dict(rows=rows, scores=scores)


def source_parameters():
    # Read the actual Ready Jacobian, public count spacing and filter derivatives.
    js = """
    const {lever} = require('./scripts/continual/face_response.cjs');
    const {step} = require('./scripts/continual/execution_memory.cjs');
    const {derivative} = require('./scripts/continual/face_policy.cjs');
    const {ready, degrees} = require('./scripts/continual/delayed_contacts.cjs');
    const bank = require('./artifacts/cl758_table_tool/prior.json');
    console.log(JSON.stringify({lever, step, ready, degrees, taps:bank.map(derivative)}));
    """
    src = json.loads(subprocess.check_output(["node", "-e", js]))
    assert src["step"] == STEP
    np.testing.assert_allclose(np.asarray(src["ready"]) * src["degrees"] / STEP,
                               np.rint(np.asarray(src["ready"]) * src["degrees"] / STEP),
                               atol=1e-10, rtol=0.)
    return src


def effect(readout, src):
    """CL761 current increment sensitivity in units of the five readout scales."""
    h, w = readout["h"], np.array(readout["weights"])
    assert h > 0 and w.shape == (3, 8)
    pitch = np.sum(w * np.clip(h - np.arange(8), 0, 1), axis=1)
    speed = []
    for t in src["taps"]:
        gain = [np.convolve(u, t) for u in w]
        at = np.arange(-1, len(gain[0]) + 1)
        speed.append([np.interp(h - .5, at, np.pad(g, 1)) for g in gain])
    return np.vstack((pitch / .35, np.array(speed) * .030 * src["lever"] / .032))


def choices(matrix, old, new):
    """Both signs of a four-count change along the least sensitive direction."""
    _, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    direction = 4 * vt[-1] / np.max(abs(vt[-1]))
    options = []
    for move in (direction, -direction):
        # JS Math.round takes ties toward positive infinity. Check the original
        # exploratory NumPy rounding against the actual proposed references.
        delta = np.floor(new + move + .5).astype(int) - new
        np.testing.assert_array_equal(delta, np.rint(move))
        diff = matrix @ delta * STEP
        if (abs(diff[0]) <= .25 and max(abs(diff[1:])) <= .125
                and max(abs(new + delta)) <= BOUND and max(abs(new + delta - old)) <= RATE):
            options.append(delta)
    return singular, options


def reissue(engine, counts, sign):
    line = dict(commands=(counts * STEP).tolist(), sign=sign)
    engine.stdin.write(json.dumps(line) + "\n")
    engine.stdin.flush()
    return np.asarray(json.loads(engine.stdout.readline()))


def cost(q):
    """Degree path in excess of absolute net movement per axis, summed over pitch."""
    d = np.diff(q[:, -4:, 1:4], axis=1)
    return (abs(d).sum(axis=1) - abs(d.sum(axis=1))).sum(axis=1)


def alternative(counts, k, delta):
    # Include the endpoint read at k+3. Its own command does not affect the label.
    alt = counts[:k + 4].copy()
    alt[k, 1:4] += delta
    for j in range(k + 1, k + 4):
        alt[j] = np.clip(counts[j], alt[j - 1] - RATE, alt[j - 1] + RATE)
    assert abs(alt).max() <= BOUND and abs(np.diff(alt, axis=0)).max() <= RATE
    return alt


def probe(record, src, w, engine):
    prep = record["prefix"]["prep"]
    all_rows = prep + record["trace"]
    issued = np.array([t["issued"] for t in all_rows])
    measured = np.array([t["measured"] for t in all_rows])
    counts = native.logs.counts(issued)
    np.testing.assert_array_equal(counts * STEP, issued)
    # Reconstruct the actor's encoder stream. Ready lies on the encoder lattice.
    q = native.logs.counts(measured[:, 1:4])
    absolute = measured[:, 1:4] / src["degrees"] + src["ready"][1:4]
    unit = 2 * np.pi / 4096
    absolute_counts = np.floor(absolute / unit + .5)
    np.testing.assert_array_equal(q, absolute_counts - np.rint(np.array(src["ready"][1:4]) / unit))
    du = np.diff(counts[:, 1:4], axis=0)
    baseline = reissue(engine, counts, record["sign"])
    np.testing.assert_array_equal(baseline[0], measured)
    probes = []
    for k, r in enumerate(record["trace"], start=len(prep)):
        if not r["readout"]:
            continue
        matrix = effect(r["readout"], src)
        old, new = counts[k-1:k+1, 1:4]
        s, options = choices(matrix, old, new)
        acc = du[k - 1] - du[k - 2]
        change = lambda d: float(np.linalg.norm(acc + d) - np.linalg.norm(acc))
        complete = k + 3 < len(counts)
        row = dict(i=r["i"], singular=s.tolist(), feasible=len(options), complete=complete,
                   smoother=any(change(d) < 0 for d in options), saturated=bool(max(abs(new-old)) == RATE),
                   trials=[])
        probes.append(row)
        if not complete or not options:
            continue
        x = np.column_stack((du[k-1], du[k-2], du[k-3], old-q[k],
                             q[k]-q[k-1], q[k-1]-q[k-2])) / RATE
        base = baseline[:, :k + 4]
        for d in options:
            proposed = x.copy()
            proposed[:, 0] += d / RATE
            score = float(((design(proposed) - design(x)) @ w).sum())
            alt = alternative(counts, k, d)
            replay = reissue(engine, alt, record["sign"])
            np.testing.assert_array_equal(replay[:, :k+1], base[:, :k+1])
            actual, quiet = (cost(replay) - cost(base)).tolist()
            unchanged = np.array_equal(alt[k+1:], counts[k+1:k+4])
            row["trials"].append(dict(delta=d.tolist(), score=score, actual=actual, quiet=quiet,
                                      acceleration=change(d), unchanged=unchanged))
    return dict(seed=record["seed"], flex=record["flex"], sign=record["sign"],
                wait=record["level"] is None, reads=probes)


def contrast(trials):
    def selected(rows):
        y = np.array([r["actual"] for r in rows])
        return dict(n=len(rows), lower=int(sum(y < -1e-8)), higher=int(sum(y > 1e-8)),
                    net=float(y.sum()), quiet_net=sum(r["quiet"] for r in rows))
    a = np.array([[r[k] for k in ("score", "acceleration", "actual", "quiet")] for r in trials])
    return dict(n=len(trials), correlation=np.corrcoef(a.T)[:2, 2:].tolist(),
                predicted=selected([r for r in trials if r["score"] < 0]),
                other=selected([r for r in trials if r["score"] >= 0]),
                smoother=selected([r for r in trials if r["acceleration"] < 0]))


def summary(rows):
    reads = [r for offer in rows for r in offer["reads"]]
    trials = [t for r in reads for t in r["trials"]]
    return dict(reads=len(reads), feasible=sum(bool(r["feasible"]) for r in reads),
                smoother=sum(r["smoother"] for r in reads), saturated=sum(r["saturated"] for r in reads),
                incomplete=sum(not r["complete"] for r in reads),
                median_singular=np.median([r["singular"] for r in reads], axis=0).tolist(),
                all=contrast(trials), fixed=contrast([t for t in trials if t["unchanged"]]))


def study():
    games, held, drops, hashes = native.stream.inputs()
    donors = [table(g) for g in games]
    obs = associations(donors, held, drops)
    w = fit(*pool(donors))[:, TARGETS.index("excess")]
    src = source_parameters()
    paths = [PANEL / f"part-{g}.json.gz" for g in range(6)]
    for path in [*paths, FILTERS, REPLAY, Path("artifacts/cl696_desk_response/results.json"),
                 Path("scripts/continual/excess_motion.py")]:
        hashes[str(path)] = sha256(path.read_bytes()).hexdigest()
    hashes[native.logs.PUBLIC] = sha256(subprocess.check_output(["git", "show", native.logs.PUBLIC])).hexdigest()
    archived = json.loads((PANEL / "results.json").read_text())["hashes"]
    assert all(hashes[str(p)] == archived[str(p)] for p in paths)
    with subprocess.Popen(["node", str(REPLAY)], text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as engine:
        rows = [probe(r, src, w, engine) for p in paths
                for r in json.loads(gzip.decompress(p.read_bytes())) if r["role"] == "body"]
    assert engine.returncode == 0 and len(rows) == 24 and sum(r["wait"] for r in rows) == 6
    return dict(hashes=hashes, observations=obs, parameters=src, weights=w.tolist(),
                results=summary(rows), rows=rows)


if __name__ == "__main__":
    start = process_time()
    result = study()
    (ROOT / "results.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(result["results"])
    print("Python CPU", process_time()-start, "child CPU", children.ru_utime + children.ru_stime)
