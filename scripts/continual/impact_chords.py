"""CL1838. Public optical prediction after the first observed rise."""
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import subprocess
from time import process_time

import numpy as np

from . import gap_bridge as source

ROOT = Path("artifacts/cl1838_impact_chords")
G = -source.GRAVITY  # Positive magnitude in 20 mm radii/s².
SIMPLE = np.array([.8, 0., 0., 0.])
REPLAY = ("carry", "cold", "shuffle", "mean", "scalar", "erase",
          "frozen", "fixed", "rise", "positive", "negative", "skip")


def secant(a, b, low):
    """Slope at the sampled low time of a parabola through two marks."""
    _, t, x = a
    _, u, y = b
    if not t < u:
        raise ValueError("non-increasing frame stamps")
    return (y-x)/(u-t) + G*((t-low)+(u-low))/2


@dataclass(frozen=True)
class Prefix:
    low: float
    read: float
    stamp: float
    height: float
    speed: float
    descent: float
    rise: float

    def features(self, erase=False):
        a = np.clip(self.descent, 0., 2.)-1.
        b = 0. if erase else np.clip(self.rise, 0., 2.)-.8
        return np.array([1., a, b, a*b])

    def height_at(self, ratio, stamp):
        dt = stamp-self.stamp
        return self.height + dt*(ratio*self.speed-G*(self.stamp-self.low+.5*dt))

    def observed(self, mark):
        return secant((self.read, self.stamp, self.height), mark, self.low)/self.speed


def evidence(last):
    p, a, b, c = last
    if any(x[2] is None for x in last):
        return None
    v = -secant(p, a, b[1])
    if v < 10.:
        return None
    return Prefix(b[1], *c, v, -secant(a, b, b[1])/v, secant(b, c, b[1])/v)


def event(key, marks, i):
    """i is the first read on which the low has been confirmed."""
    e = evidence(marks[i-3:i+1]) if i >= 3 else None
    target = marks[i+2] if i+2 < len(marks) else None
    if target and target[2] is None:
        target = None
    return key, e, target


def drop(key, marks):
    # CL1103 stored host reads in ms and frame stamps in seconds.
    marks = [(read/1000., stamp, y) for read, stamp, y in marks]
    seen = []
    for i, m in enumerate(marks):
        if m[2] is None:
            continue
        seen.append(m)
        if len(seen) < 3 or seen[-2][0] < 0:
            continue
        a, b, c = seen[-3:]
        if b[2] < min(a[2], c[2], 3.8):
            return key, (evidence(seen[-4:]) if len(seen) >= 4 else None), (
                marks[i+2] if i+2 < len(marks) and marks[i+2][2] is not None else None)
    return key, None, None


def table_events(game, index):
    """Count one approaching crossing per passage, including unsupported cases."""
    for j, p in enumerate(game["points"]):
        track = [o[1] for o in p["obs"][::2]]
        marks = [(i/30., i/30., v[2]/source.RADIUS if v else None)
                 for i, v in enumerate(track)]
        key = None
        for i, v in enumerate(track):
            if not v or v[4] <= .85 or v[1] < 0.:
                if key:
                    yield key, None, None
                    key = None
                continue
            if i and track[i-1] and track[i-1][1] < 0. and track[i-1][4] > .85:
                key = f"{index}/{j}/{i}"
            if not key or i < 2:
                continue
            a, b, c = track[i-2:i+1]
            if (a and b and min(a[4], b[4]) > .85 and b[1] >= 0.
                    and b[2] < min(.90, a[2], c[2])):
                yield event(key, marks, i)
                key = None
        if key:
            yield key, None, None


def fit(events):
    usable = [(p, z) for _, p, z in events if p and z]
    y = np.clip([p.observed(z) for p, z in usable], 0., 1.5)

    def ridge(erase=False, offset=0):
        x = np.array([p.features(erase) for p, _ in usable])
        return np.linalg.solve(x.T@x + np.diag([0., 1., 1., 1.]), x.T@np.roll(y, offset))

    w = ridge()
    return dict.fromkeys(("carry", "frozen", "positive", "negative", "skip"), w) | {
        "shuffle": ridge(offset=1), "erase": ridge(erase=True),
        "mean": np.array([np.mean(y), 0., 0., 0.]),
        **dict.fromkeys(("cold", "scalar", "fixed", "rise"), SIMPLE)}


class Learner:
    """A regularized innovation model with the table predictor as prior mean."""

    def __init__(self, priors):
        self.priors = priors
        self.gram = {k: np.eye(4) for k in priors}
        self.rhs = {k: np.zeros(4) for k in priors}
        self.count = dict.fromkeys(priors, 0)

    def copy(self):
        other = Learner(self.priors)
        other.gram = {k: v.copy() for k, v in self.gram.items()}
        other.rhs = {k: v.copy() for k, v in self.rhs.items()}
        other.count = self.count.copy()
        return other

    @staticmethod
    def representation(p, k):
        return np.array([1., 0., 0., 0.]) if k == "scalar" else p.features(k == "erase")

    def predict(self, p):
        return {k: (float(self.representation(p, k) @
                          (w + np.linalg.solve(self.gram[k], self.rhs[k])))
                    if k != "rise" else p.rise) for k, w in self.priors.items()}

    def update(self, p, predictions, y, away):
        y = float(np.clip(y, 0., 1.5))
        for k, w in self.priors.items():
            if (k in ("frozen", "fixed", "rise") or (k == "skip" and away)
                    or (k == "positive" and y <= predictions[k])
                    or (k == "negative" and y >= predictions[k])):
                continue
            x = self.representation(p, k)
            self.gram[k] += np.outer(x, x)
            self.rhs[k] += x * (y-x@w)
            self.count[k] += 1

    def sequence(self, events, group, *, away=True):
        rows = []
        latest = -float("inf")
        for order, (key, p, z) in enumerate(events):
            row = dict(key=key, group=group, order=order, prior_n=self.count["carry"])
            rows.append(row)
            if not p:
                continue
            if not away:
                if rows[:-1] and rows[-2]["key"].split("/")[:2] != key.split("/")[:2]:
                    latest = -float("inf")
                assert latest <= p.read
            pred = self.predict(p)
            row.update(prefix=vars(p), prediction=pred)
            if not z:
                continue
            y = p.observed(z)
            latest = z[0]
            row.update(target=z, ratio=y, lead_ms=1000*(z[1]-p.read),
                       errors={k: p.height_at(r, z[1])-z[2] for k, r in pred.items()})
            self.update(p, pred, y, away)
        return rows


def summary(seq):
    rows = [r for r in seq if "errors" in r]
    keys = list(dict.fromkeys(r["group"] for r in rows))
    out = dict(n=len(rows), offers=len(seq), issued=sum("prediction" in r for r in seq))
    if not rows:
        return out
    out.update(lead_ms=median(r["lead_ms"] for r in rows),
               late=sum(r["lead_ms"] <= 0 for r in rows),
               clipped=sum(not 0 <= r["ratio"] <= 1.5 for r in rows))
    ref = [abs(r["errors"]["carry"]) for r in rows]
    for k in REPLAY:
        err = [r["errors"][k] for r in rows]
        gains = [abs(y)-x for x, y in zip(ref, err)]
        delta = [sum(y for r, y in zip(rows, gains) if r["group"] == a) for a in keys]
        omit = sum(delta)-max(delta)
        mae = mean(map(abs, err))
        out[k] = dict(mae=mae, bias=mean(err), wins=sum(d > 1e-10 for d in gains),
                      losses=sum(d < -1e-10 for d in gains), omit=omit,
                      passes=mean(ref) <= .9*mae and omit > 0.)
    return out


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def run():
    files = [source.TABLE, ROOT/"PROTOCOL.md", Path(__file__), Path(source.__file__),
             Path(source.lens.__file__)]
    games = read(source.TABLE)["games"]
    assert len(games) == 24
    train = [e for i, g in enumerate(games[:16]) for e in table_events(g, i)]
    prior = fit(train)
    raw = subprocess.check_output(["git", "show", source.lens.DESK])
    desk = Learner(prior)
    recorded = [desk.sequence([drop(k, marks)], k)[0]
                for k, marks in source.desk(raw).items()]
    simulated, counts = [], [desk.count.copy()]
    for j in range(8):
        seq = []
        for i in range(6*j, 6*j+6):
            path = Path("artifacts/cl1813_repeat_land")/str(i//24)/f"active-{i%24}.json.gz"
            files.append(path)
            item, = read(path)
            seq.append(drop(item["seed"], source.simulated(item)))
        actor = Learner(prior)
        simulated.extend(actor.sequence(seq, j))
        counts.append(actor.count)
    revisit, probe = [], []
    checkpoint = desk.copy()
    for i, g in enumerate(games[16:], 16):
        seq = list(table_events(g, i))
        probe.extend([r for r in checkpoint.copy().sequence(seq, i, away=False)
                      if "errors" in r][:5])
        revisit.extend(desk.sequence(seq, i, away=False))
    chunks = dict(real=recorded, real_first=recorded[:1], real_later=recorded[1:],
                  sim=simulated, sim_first=simulated[::6],
                  sim_later=[r for r in simulated if r["order"]],
                  sim_repeat=[r for r in simulated if r["order"] in (1, 2, 4)],
                  sim_change=simulated[3::6], sim_restored=simulated[5::6],
                  table=revisit, table_first=[r for r in revisit if r["order"] == 0],
                  table_five=probe)
    stats = {k: summary(v) for k, v in chunks.items()}
    gate = {k: all(stats[k][model]["passes"] for model in
                   ("frozen", "cold", "shuffle", "scalar", "rise"))
            for k in ("real_later", "sim_later")}
    probe_stats = stats["table_five"]
    gate["retained"] = probe_stats["carry"]["mae"] <= 1.05*probe_stats["skip"]["mae"]
    return dict(acquisition=dict(total=len(train), issued=sum(p is not None for _, p, _ in train),
                                 n=sum(bool(p and z) for _, p, z in train)),
                priors={k: v.tolist() for k, v in prior.items()}, stats=stats, gate=gate,
                rows=dict(real=recorded, sim=simulated, table=revisit, probe=probe),
                counts=counts, desk=source.lens.DESK, digest=sha256(raw).hexdigest(),
                pins={str(f.resolve().relative_to(Path.cwd())): sha256(f.read_bytes()).hexdigest()
                      for f in files})


if __name__ == "__main__":
    d = run()
    print(d["acquisition"], d["priors"]["carry"], d["gate"])
    print(list(REPLAY))
    for k, block in d["stats"].items():
        print(k, block["n"], block["offers"], *(round(block[m]["mae"], 3) for m in REPLAY))
    with (ROOT/"results.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(d, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    print(process_time())
