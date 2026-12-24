"""CL819. Public, file-only transfer of a two-rate forward response model."""
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

ROOT = Path("artifacts/cl819_phase_transfer")
DONOR = ROOT.parent / "cl651_fresh_motion/carry/live-3.json.gz"
RETURN = ROOT.parent / "cl710_return_labels/baseline/live-0.json.gz"
TICK = 360 / 4096
STRIDE = 5.2 / 60
RATIO = 8 * TICK / np.rad2deg(.8 * STRIDE)
# Native joint stops in radians. Use only axes 1, 2, 3 in both interfaces.
LOW = np.array([-1.7453292519943224, -1.69, -1.6580628494556928])
HIGH = np.array([1.7453292519943366, 1.69, 1.6580627293335335])
PRIOR = np.array([0., .25, .5, .25] + [0.] * 12)
ARMS = ("carry", "reset", "frozen", "rotated", "confidence", "pooled", "cold", "zero")
STAGES = ("first", "second", "return")
WINDOWS = dict(first=1, early=5, all=None)


@dataclass
class Rows:
    x: np.ndarray  # interval, joint, change history
    y: np.ndarray  # interval, joint (degrees)

    def __getitem__(self, s):
        return Rows(self.x[s], self.y[s])


def history(early, late):
    """Both changes have been issued. No subsequent measurement is included."""
    commands = np.stack([early, late], axis=2)
    past = np.pad(commands, ((7, 0), (0, 0), (0, 0)))
    window = np.lib.stride_tricks.sliding_window_view(past, 8, axis=0)
    return window[..., ::-1].reshape(len(commands), 3, 16)


def point_rows(point, phase=0):
    # obs[t] precedes actions[t]. Reference[t+1] is a check, never a feature.
    q, ref = np.asarray([o[2:] for o in point["obs"]]).transpose(1, 0, 2)[:, :, 1:4]
    u = np.asarray(point["actions"])[:, 1:4]
    sent = np.clip(ref + STRIDE * u, LOW, HIGH)
    np.testing.assert_allclose(sent[:-1], ref[1:], atol=1e-12, rtol=0.)
    inc = np.rad2deg(sent - ref)
    # For the shifted schedule there was no intervening initial write.
    assert phase in (0, 1) and not inc[:phase].any()
    i = np.arange(phase, len(q) - 2, 2)
    return Rows(history(inc[i], inc[i + 1]), np.rad2deg(q[i + 2] - q[i]))


def table(game, phase=0):
    assert game["complete"]
    points = [point_rows(p, phase) for p in game["points"]]
    return Rows(np.concatenate([p.x for p in points]), np.concatenate([p.y for p in points]))


def midpoint_checks(games, phase):
    """Descriptive table baselines using the read already available at write two."""
    checks = []
    for game in games:
        current, previous = [], []
        for point in game["points"]:
            q = np.asarray([obs[2][1:4] for obs in point["obs"]])
            inc = np.rad2deg(np.diff(q, axis=0))
            i = np.arange(phase, len(q) - 2, 2)
            previous.append(inc[i])
            current.append(inc[i + 1])
        mask = np.any(table(game, phase).x != 0., axis=(1, 2))
        observed, target = np.concatenate(previous)[mask], np.concatenate(current)[mask]
        checks.append(np.array([[abs(target[:n]).mean(), abs(target[:n] - observed[:n]).mean()]
                                for n in WINDOWS.values()]))
    return {window: dict(hold=float(v[0]), linear=float(v[1]))
            for window, v in zip(WINDOWS, np.mean(checks, axis=0), strict=True)}


def desk(parent, child):
    """Consecutive actual receipts across preparation, play and supervised return."""
    first = parent["prefix"]["prep"] + parent["trace"]
    recovery = child["recovery"]
    assert len(recovery) == 30 and parent["seed"] == child["previous"]
    assert recovery[-1]["issued"] == child["origin"] == parent["prefix"]["origin"]
    reads = first + recovery + child["trace"]
    # Reconstruct the public 4096-count encoder stream as in test_second_drop.
    q = np.asarray([r["measured"][1:4] for r in reads])
    q = np.floor(q / TICK + .5) * TICK
    for i, receipt in enumerate(reads):
        if "encoder" in receipt:
            np.testing.assert_array_equal(q[i], receipt["encoder"][1:4])
    u = np.asarray([r["issued"][1:4] for r in reads])
    inc = np.diff(u, axis=0, prepend=np.zeros((1, 3)))
    assert np.max(np.abs(inc)) <= 8 * TICK
    x = history(inc[:-1], np.zeros_like(inc[:-1]))
    rows = Rows(x, np.diff(q, axis=0))
    # Assign each interval by its command time. First recovery and first
    # follow-up reads supply the preceding intervals' final labels.
    return rows[:len(first)], rows[:len(first) + len(recovery)], rows[len(first) + len(recovery):], rows


@dataclass
class Moments:
    gram: np.ndarray
    rhs: np.ndarray

    def __add__(self, other):
        return Moments(self.gram + other.gram, self.rhs + other.rhs)

    def solve(self):
        return np.linalg.solve(self.gram, self.rhs[..., None])[..., 0]


def start():
    return Moments(.25 * np.tile(np.eye(16), (3, 1, 1)), .25 * np.tile(PRIOR, (3, 1)))


def evidence(rows, scale=1.):
    design = rows.x.transpose(1, 2, 0) * scale
    return Moments(design @ design.transpose(0, 2, 1),
                   (design @ (rows.y.T * scale)[..., None])[..., 0])


def desk_projection(bank):
    """Eliminate the second slot exactly when subsequent writes are all 30 Hz."""
    c = bank.gram[:, :8, 8:]
    d = bank.gram[:, 8:, 8:]
    mult = np.linalg.solve(d, c.transpose(0, 2, 1)).transpose(0, 2, 1)
    return Moments(bank.gram[:, :8, :8] - mult @ c.transpose(0, 2, 1),
                   bank.rhs[:, :8] - (mult @ bank.rhs[:, 8:, None])[..., 0])


def incoming(base, transfer):
    """Rotate only the new evidence. Confidence keeps base coefficients."""
    full = base + transfer
    rotated = Moments(np.roll(transfer.gram, -1, axis=0), np.roll(transfer.rhs, -1, axis=0))
    confidence_rhs = (transfer.gram @ base.solve()[..., None])[..., 0]
    return dict(carry=full, reset=base, rotated=base + rotated,
                confidence=base + Moments(transfer.gram, confidence_rhs), cold=start())


def prequential(rows, base, transfer, scale=1.):
    """Batch implementation of prediction on strict prefixes, then learning."""
    supported = np.any(rows.x != 0., axis=(1, 2))
    x, y = rows.x[supported], rows.y[supported]
    if not len(x):
        return {}
    # Rows with zero design contribute nothing to the normal equations.
    # Prefix row i contains the outcomes up to and including i-1 only.
    dx = x[:-1] * scale
    gram = dx[..., :, None] * dx[..., None, :]
    rhs = dx * (y[:-1] * scale)[..., None]
    previous = Moments(np.insert(gram.cumsum(axis=0), 0, 0., axis=0),
                       np.insert(rhs.cumsum(axis=0), 0, 0., axis=0))
    banks = incoming(base, transfer)
    predicted = {}
    for name, bank in banks.items():
        weights = (previous + bank).solve()
        predicted[name] = np.sum(weights * x, axis=-1)
    full = banks["carry"]
    predicted["frozen"] = np.sum(full.solve() * x, axis=-1)
    # Fit one response to all axes, one copy of the original ridge.
    state = previous + full
    pooled = Moments(state.gram.sum(axis=1) - .5 * np.eye(16), state.rhs.sum(axis=1) - .5 * PRIOR)
    predicted["pooled"] = np.sum(pooled.solve()[:, None] * x, axis=-1)
    predicted["zero"] = np.zeros_like(y)
    return {name: np.abs(predicted[name] - y) for name in ARMS}


def assess(rows, base, transfer, scale=1.):
    errors = prequential(rows, base, transfer, scale)
    return dict(total=len(rows.x), supported=len(errors.get("carry", [])),
                windows={k: {arm: float(e[:n].mean()) for arm, e in errors.items()}
                         for k, n in WINDOWS.items()})


def inputs():
    hashes = {}

    def load(path):
        data = path.read_bytes()
        hashes[str(path)] = sha256(data).hexdigest()
        return json.loads(gzip.decompress(data))

    a, b = load(DONOR)["games"], load(RETURN)["games"]
    assert len(a) == 24 and len(b) == 8

    def ids(games):
        return {p["card"]["id"] for g in games for p in g["points"]}

    assert ids(a).isdisjoint(ids(b))
    assert len({g["points"][0]["card"]["id"] for g in b}) == 8
    drops = []
    waits = 0
    for group in range(4):
        rows = load(ROOT.parent / f"cl807_scene_ready/bank-{group}.json.gz")
        parents = {row["seed"]: row for row in rows if row["role"] == "bank"}
        for row in load(ROOT.parent / f"cl814_second_drop/part-{group}.json.gz"):
            if row["role"] != "carry":
                continue
            if row["level"] is None:
                waits += 1
                continue
            parent = parents[row["previous"]]
            drops.append((parent["seed"], row["seed"], desk(parent, row)))
    assert len(drops) == len({p for p, _, _ in drops}) == 24 and waits == 4
    return a, b, drops, hashes


def summarize(records, stage):
    groups = {}
    for r in records:
        key = r["held"] if stage == "return" else r["parent"]
        if r[stage]["supported"]:
            groups.setdefault(key, []).append(r[stage]["windows"])

    def grouped(window):
        return np.array([[np.mean([v[window][a] for v in g]) for a in ARMS] for g in groups.values()])

    def contrast(d):
        return dict(improved=int((d > 1e-12).sum()), worse=int((d < -1e-12).sum()),
                    net=float(d.mean()), trimmed=float((d.sum() - d.max()) / (len(d) - 1)))

    scores = {k: dict(zip(ARMS, grouped(k).mean(axis=0), strict=True)) for k in WINDOWS}
    early = grouped("early")
    effects = {a: contrast(early[:, i] - early[:, 0]) for i, a in enumerate(ARMS) if i}
    m = scores["early"]
    tests = {a: bool(m["carry"] <= .9 * m[a]) for a in ("reset", "frozen", "rotated")}
    tests.update({a: bool(m["carry"] < m[a]) for a in ("confidence", "pooled")})
    tests.update(trim=effects["reset"]["trimmed"] > 0.,
                 full=bool(scores["all"]["carry"] <= scores["all"]["reset"]))
    return dict(scores=scores, effects=effects, tests=tests, passed=all(tests.values()),
                groups=len(groups), covered=sum(r[stage]["supported"] > 0 for r in records),
                full_five=sum(r[stage]["supported"] >= 5 for r in records),
                supported=sum(r[stage]["supported"] for r in records),
                total=sum(r[stage]["total"] for r in records))


def panel(a, b, drops, phase=0, scale=1.):
    held = [table(g, phase) for g in b]
    records = []
    for k, (parent, child, (first, pref, second, both)) in enumerate(drops):
        donor = table(a[k], phase)
        initial = evidence(donor, scale)
        stored = start() + initial
        complete = evidence(both)
        # A descriptive measure of phase dependence. It has no effect on
        # prediction or scoring. Subtract the unchanged diagonal ridge.
        effective = desk_projection(stored).gram - .25 * np.eye(8)
        design = dict(early_table=float(np.trace(initial.gram[:, :8, :8], axis1=1, axis2=2).sum()),
                      late_table=float(np.trace(initial.gram[:, 8:, 8:], axis1=1, axis2=2).sum()),
                      conditioned_table=float(np.trace(effective, axis1=1, axis2=2).sum()),
                      desk=float(np.trace(complete.gram, axis1=1, axis2=2).sum()))
        j = k % 8
        records.append(dict(donor=a[k]["points"][0]["card"]["id"], parent=parent, followup=child,
                            held=b[j]["points"][0]["card"]["id"], design=design,
                            first=assess(first, start(), initial),
                            second=assess(second, stored, evidence(pref)),
                            **{"return": assess(held[j], stored, complete, scale)}))
    scores = {s: summarize(records, s) for s in STAGES}
    design = {k: float(np.median([r["design"][k] for r in records])) for k in records[0]["design"]}
    return dict(summary=scores, median_energy=design, records=records, phase=phase, scale=scale,
                midpoint_checks=midpoint_checks(b, phase),
                passed=scores["first"]["passed"] and scores["return"]["passed"])


def report():
    a, b, drops, hashes = inputs()
    for source in (ROOT / "PROTOCOL.md", Path(__file__)):
        hashes[str(source.resolve().relative_to(Path.cwd()))] = sha256(source.read_bytes()).hexdigest()
    return dict(hashes=hashes, raw=panel(a, b, drops), normalized=panel(a, b, drops, scale=RATIO),
                shifted=panel(a, b, drops, phase=1))


if __name__ == "__main__":
    started = process_time()
    result = report()
    (ROOT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key in ("raw", "normalized", "shifted"):
        print(key, result[key]["median_energy"])
        for task, stats in result[key]["summary"].items():
            print(task, stats["covered"], stats["passed"], stats["scores"]["early"])
    print("CPU", process_time() - started)
