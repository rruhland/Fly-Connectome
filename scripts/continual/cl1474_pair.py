"""CL1474. Conditional joint increments for two prescribed sensory effects."""
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np


ROOT = Path("artifacts/cl1474_pair")
PROTOCOL = ROOT / "PROTOCOL.md"
LOCK = "7c9205de3414bcafeefbb1571332bcba0770840ec4675df1927878e8044ef8fd"
TABLE_UNIT = 2 * .8 * 5.2 / 60 / 8
H, K = 16, 8
DEADLINES = (8, 16)
ALL, PITCH = np.arange(5), np.arange(1, 4)
SMOOTH = .8 ** np.abs(np.subtract.outer(np.arange(H), np.arange(H)))
NEUTRAL = np.array([.25, .50, .25, 0, 0, 0, 0, 0])
ROLES = ("paired", "frozen", "reset", "serial", "wrong", "generic", "cold", "skip", "restart")


def lagged(u):
    """Increment at the most recent completed write comes first."""
    padded = np.pad(u, ((K-1, 0), (0, 0)))
    return np.lib.stride_tricks.sliding_window_view(padded, K, axis=0)[..., ::-1]


class Response:
    """Per-axis ridge moments. A static change settles to the issued value."""
    def __init__(self, prior):
        self.gram = np.tile(32. * np.eye(K), (5, 1, 1))
        self.rhs = 32. * np.broadcast_to(prior, (5, K)).copy()

    def learn(self, axes, changes, measured):
        x = lagged(changes).transpose(1, 2, 0)
        y = np.diff(measured, axis=0)
        self.gram[axes] += x @ x.transpose(0, 2, 1)
        self.rhs[axes] += (x @ y.T[..., None])[..., 0]

    def fit(self, axes):
        rhs = self.rhs[axes]
        solves = np.linalg.solve(self.gram[axes], np.stack((rhs, np.ones_like(rhs)), axis=-1))
        g, direction = solves[..., 0], solves[..., 1]
        return g + direction * ((1.-g.sum(1))/direction.sum(1))[:, None]


def shape(measured, swap=False):
    """Pool complete encoder windows, preserving marginal moments in the control."""
    changes = np.diff(np.stack(measured), axis=1)
    if swap:
        changes[:, 8:] = np.roll(changes[:, 8:], len(changes)//2, axis=0)
    d = changes.transpose(0, 2, 1).reshape(-1, H)
    c = d.T @ d
    return .8 * H * c / np.trace(c) + .2 * SMOOTH


def gains(c, tick, g, deadlines):
    """Regression of the next write on the previous one and measured effect goals.

    Return the direct readout. No candidate command sequence is constructed.
    A unit reference change contributes F(h) to position at horizon h.
    """
    step = np.r_[0., g.cumsum()]
    step[-1] = 1.

    def effect(h):
        return step[np.clip(h, 0, K)]

    left = H - tick
    index = np.arange(left)
    age = np.arange(1, K+1)
    # Subtract the part explained by recent writes. Decay the measured
    # tracking discrepancy to avoid extrapolating a single quantization error.
    def pending(h):
        decay = .5**h
        return np.r_[1.-decay, decay, effect(h+age)-1. - decay*(effect(age)-1.)]

    z, b = [], []
    for t in deadlines:
        h = t - tick
        if h <= 0:
            raise ValueError("Deadline already passed")
        z.extend((effect(h-index), effect(h-index)-effect(h-1-index)))
        b.extend((pending(h), pending(h)-pending(h-1)))
    z = np.array(z)
    s = c[tick:, tick:]
    prev = np.zeros(left)
    if tick:
        cross = c[tick:, tick-1]
        prev = cross / (c[tick-1, tick-1] + .1)
        s = s - np.outer(prev, cross)
    x = z @ s
    # Velocity tolerance is half the position tolerance in exchange units.
    a = np.linalg.solve(x @ z.T + np.diag([.04, .01] * len(deadlines)), x[:, 0])
    w = np.r_[a, -a @ b]
    w[len(a)+2] += prev[0] - a @ (z @ prev)
    return w


def issue(c, response, tick, deadlines, request, reference, encoder, past):
    """Use only active public goals and receipts. Read before issuing."""
    features = np.vstack((request, reference, encoder, past))
    w = np.stack([gains(c, tick, g, deadlines) for g in response])
    change = np.rint((features * w.T).sum(0))
    change = np.clip(change, np.maximum(-8, past[0]-8), np.minimum(8, past[0]+8))
    return np.clip(reference+change, -34, 34) - reference


@dataclass
class Task:
    name: str
    goal: np.ndarray  # position, velocity, position, velocity
    scale: float


def prescribe(name, window):
    """Define a separate diagnostic movement, with no further trajectory input."""
    q = np.array(window, float)
    q -= q[0].copy()
    goal = np.vstack([[q[t], q[t]-q[t-1]] for t in DEADLINES])
    scale = 1./max(1., abs(goal[::2]).max()/28., abs(goal[1::2]).max()/6.)
    return Task(name, scale * goal, float(scale))


def anchors(observations):
    after = 0
    for i, (_, optical, *_rest) in enumerate(observations):
        if i >= after and optical and optical[1] <= -1.50 and optical[4] < -1.:
            yield i
            after = i + 41


def extract(games, body=None):
    rows, missing = [], []
    for i, game in enumerate(games):
        taken = []
        for j, point in enumerate(game["points"]):
            obs = point["obs"]
            q, ref = np.asarray([x[2:] for x in obs]).transpose(1, 0, 2) / TABLE_UNIT
            if body is not None:
                body.learn(ALL, np.diff(ref[::2], axis=0), q[::2])
            for k in anchors(obs):
                name = f"game{i}/point{j}/tick{k}"
                if k < H or k+H >= len(obs):
                    missing.append(name)
                    continue
                taken.append((name, q[k-H:k+H+1:2]))
        rows.append(taken)
    return rows, missing


def bounce(records):
    rows, missing = [], []
    for i, item in enumerate(records):
        trace = item["trace"]
        start = next((t for t, event in enumerate(trace) if event["started"]), None)
        if start is None or start+H >= len(trace):
            missing.append([i, "inactive" if start is None else "short"])
            continue
        q = np.asarray([x["encoder"] for x in trace[start:start+H+1]]) * (4096/360)
        np.testing.assert_allclose(q, q.round(), rtol=0, atol=1.e-7)
        rows.append(prescribe(f"activation{i}", q))
    return rows, missing


class Queued:
    """Evaluator only. Four second-order simulated servos with a pure delay."""
    def __init__(self, index, axes):
        self.queue = [np.zeros(len(axes)) for _ in range(1+index%2)]
        self.gain = (.43, .55, .33, .40)[index] * np.array([1., .85, 1.10, 1.20, .90])[axes]
        self.inertia = (.15, .22, .33, .12)[index]
        self.q = np.zeros(len(axes))
        self.speed = np.zeros(len(axes))

    def observe(self):
        return np.rint(self.q)

    def advance(self, target):
        self.queue.append(target.copy())
        error = self.queue.pop(0) - self.q
        self.speed = np.clip(self.inertia*self.speed + self.gain*error, -7., 7.)
        self.q += self.speed


def motion(x):
    d = np.diff(x[:H+1], axis=0)
    signs = [np.sign(a[a != 0]) for a in d.T]
    turns = sum(np.count_nonzero(np.diff(a)) for a in signs)
    jerk = np.diff(d, n=2, axis=0)
    return dict(travel=float(abs(d).sum(0).mean()), turns=turns/len(signs),
                jerk_ratio=float(np.linalg.norm(jerk)/max(1., np.linalg.norm(d))))


def execute(task, c, body, index, axes, serial=False, learn=True):
    machine = Queued(index, axes)
    r = np.zeros((H+K+1, len(axes)))
    q = np.zeros_like(r)
    q[0] = machine.observe()
    past = np.zeros((K, len(axes)))
    response = body.fit(axes)
    for tick in range(H+K):
        if tick < H:
            # Both players receive the second request after deadline one.
            visible = [j for j, t in enumerate(DEADLINES) if t > tick]
            if serial:
                visible = visible[:1]
            deadlines = [DEADLINES[j] for j in visible]
            target = np.vstack([task.goal[2*j:2*j+2] for j in visible])
            change = issue(c, response, tick, deadlines, target, r[tick], q[tick], past)
            past[1:] = past[:-1].copy()
            past[0] = change
        else:
            change = 0.
        r[tick+1] = r[tick]+change
        machine.advance(r[tick+1])
        q[tick+1] = machine.observe()
    changes = np.diff(r, axis=0)
    assert np.max(abs(r)) <= 34 and np.max(abs(changes)) <= 8
    assert np.max(abs(np.diff(changes, axis=0, prepend=np.zeros_like(r[:1])))) <= 8
    if learn:
        body.learn(axes, changes, q)
    sensed = np.vstack([[q[t], q[t]-q[t-1]] for t in DEADLINES])
    error = abs(sensed-task.goal)
    loss = (error[::2]+2*error[1::2]).mean(1)
    return dict(id=task.name, loss=float(loss.mean()), deadlines=loss.tolist(),
                success=bool(loss.max() <= 4.), errors=error.mean(1).tolist(),
                issued=motion(r), measured=motion(q), first=changes[0].tolist(),
                settling=float(abs(np.diff(q[H:], axis=0)).sum(0).mean()),
                trace_sha256=sha256(np.stack((r, q)).astype("<i2").tobytes()).hexdigest())


def history(table, interruption, index, role, prior, covariances):
    c = covariances.get(role, covariances["paired"])
    initial = Response(NEUTRAL if role == "cold" else prior)
    state = deepcopy(initial)
    out = {}
    for phase, requests, axes in (("table", table, ALL), ("bounce", interruption, PITCH),
                                  ("return", table, ALL)):
        treatment = (index+1)%4 if phase == "bounce" and index%2 else index
        if role == "restart":
            state = deepcopy(initial)
        learn = role != "frozen" and not (role == "skip" and phase == "bounce")
        out[phase] = [execute(task, c, deepcopy(initial) if role == "reset" else state,
                              treatment, axes, role == "serial", learn)
                      for task in requests]
    return out


def summarize(groups, subset=slice(None)):
    selected = [g[subset] for g in groups if g[subset]]
    if not selected:
        return None

    def avg(f):
        return np.mean([np.mean([f(r) for r in g], axis=0) for g in selected], axis=0)

    def move(k):
        return {key:float(avg(lambda r: r[k][key])) for key in ("turns", "travel", "jerk_ratio")}

    return dict(n=sum(map(len, selected)), loss=float(avg(lambda r:r["loss"])),
                deadlines=avg(lambda r:r["deadlines"]).tolist(),
                errors=avg(lambda r:r["errors"]).tolist(),
                successes=sum(r["success"] for g in selected for r in g),
                settling=float(avg(lambda r:r["settling"])),
                issued=move("issued"), measured=move("measured"),
                by_history=[float(np.mean([r["loss"] for r in g])) for g in selected])


def compare(main, other):
    gains, displaced, changed, per = [], [], 0, []
    for i, (one, two) in enumerate(zip(main, other, strict=True)):
        differences = []
        for m, o in zip(one, two, strict=True):
            assert m["id"] == o["id"]
            key = [i, m["id"]]
            if m["success"] > o["success"]:
                gains.append(key)
            if m["success"] < o["success"]:
                displaced.append(key)
            changed += m["first"] != o["first"]
            differences.append(o["loss"] - m["loss"])
        per.append(float(np.mean(differences)))
    baseline = summarize(other)["loss"]
    return dict(gain=float(np.mean(per)), omit_best=float((sum(per)-max(per))/(len(per)-1)),
                fractional=float(np.mean(per))/baseline if baseline else None, histories=per,
                gains=gains, displaced=displaced, changed_first_actions=changed)


def inputs():
    if sha256(PROTOCOL.read_bytes()).hexdigest() != LOCK:
        raise ValueError("Protocol changed")
    entries = [line.split() for line in PROTOCOL.read_text().splitlines() if "  artifacts/" in line]
    if len(entries) != 6:
        raise ValueError("Expected six pinned inputs")
    pins = {}
    for file in [PROTOCOL, Path(__file__), Path("tests/test_cl1474_pair.py")]:
        pins[str(file.resolve().relative_to(Path.cwd()))] = sha256(file.read_bytes()).hexdigest()
    data = []
    for expected, file in entries:
        raw = Path(file).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("Archive changed")
        pins[file] = expected
        data.append(json.loads(gzip.decompress(raw)))
    return pins, data


def run():
    start = process_time()
    pins, (donor, held, *parts) = inputs()
    assert len(donor["games"]) == 24 and len(held["games"]) == 8
    learned = Response(NEUTRAL)
    training, omitted = extract(donor["games"], learned)
    windows = [q for group in training for _, q in group]
    prior = learned.fit(ALL)
    cov = dict(paired=shape(windows), wrong=shape(windows, True), generic=SMOOTH, cold=SMOOTH)
    c, w = cov["paired"], cov["wrong"]
    np.testing.assert_allclose(c[:8, :8], w[:8, :8], atol=1.e-12)
    np.testing.assert_allclose(c[8:, 8:], w[8:, 8:], atol=1.e-12)
    table, short = extract(held["games"])
    tasks = [[prescribe(*p) for g in table[2*i:2*i+2] for p in g] for i in range(4)]
    interruptions, inactive = zip(*(bounce(records) for records in parts), strict=True)
    assert all(tasks) and all(interruptions)
    roster = [[dict(id=t.name, scale=t.scale, goal=t.goal.tolist()) for t in a+b]
              for a, b in zip(tasks, interruptions, strict=True)]
    rows = {role:[history(a, b, i, role, prior, cov)
                  for i, (a, b) in enumerate(zip(tasks, interruptions, strict=True))]
            for role in ROLES}
    assert rows["frozen"] == rows["reset"]
    for i, paired in enumerate(rows["paired"]):
        assert paired["table"] == rows["skip"][i]["table"] == rows["restart"][i]["table"]
        assert paired["table"][0] == rows["frozen"][i]["table"][0]
        assert rows["frozen"][i]["table"] == rows["frozen"][i]["return"]
    summary, contrasts = {}, {}
    for phase in ("table", "bounce", "return"):
        groups = {k:[x[phase] for x in games] for k, games in rows.items()}
        summary[phase] = {k:dict(all=summarize(g), first=summarize(g, slice(1)),
                                 next_four=summarize(g, slice(1, 5)), later=summarize(g, slice(5)))
                          for k, g in groups.items()}
        contrasts[phase] = {k:compare(groups["paired"], v) for k, v in groups.items() if k != "paired"}
    contrasts["revisit_vs_initial"] = compare([x["return"] for x in rows["paired"]],
                                               [x["table"] for x in rows["paired"]])
    t = summary["table"]
    passed = t["paired"]["all"]["deadlines"][0] <= t["serial"]["all"]["deadlines"][0]
    for role in ("frozen", "reset", "serial", "wrong", "generic", "cold"):
        d = contrasts["table"][role]
        passed &= d["fractional"] >= .1 and d["omit_best"] > 0
    result = dict(pins=pins, numpy=np.__version__, donor_windows=len(windows),
                  exclusions=dict(donor=omitted, table=short, bounce=inactive),
                  response=prior.tolist(), shape=c.tolist(), wrong_shape=w.tolist(),
                  roster=roster, passed=passed, summary=summary, contrasts=contrasts,
                  rows=rows, cpu=process_time()-start)
    with (ROOT / "results.json").open("x") as fp:
        json.dump(result, fp, allow_nan=False, separators=(",", ":"))
        fp.write("\n")
    print(f"donors={len(windows)}  tests={list(map(len, tasks))}  pass={passed} cpu={result['cpu']:.3f}")


if __name__ == "__main__":
    run()
