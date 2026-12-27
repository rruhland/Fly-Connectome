"""CL1697. Reissue public commands without encoder resets or simulator imports."""
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import capture_band as arm, hold_forecast as desk, relaxing_shoulder

ROOT = Path("artifacts/cl1697_capture_band")
LOCK = "18d0ff26158bbcc5c219803946c1de5348e99ddfe405465321f0822efdb49f4d"
PRIOR = ROOT.parent/"cl1661_relaxing_shoulder/results.json.gz"


def samples(raw):
    writes = {}
    for row in csv.DictReader(StringIO(raw)):
        writes.setdefault(row["id"], []).append(bool(int(row["wrote"])))
    for key, trace in desk.read(StringIO(raw)):
        t, u, q = map(np.asarray, zip(*trace, strict=True))
        u, q = (np.rint(a*4096/360).astype(int) for a in (u, q))
        yield dict(id=int(key), u=u, q=q[:, 0], t=t, write=np.array(writes[key]),
                   hold=np.r_[False, (u[1:] == u[:-1]).all(axis=1)])


def pack(rows):
    length = [len(r["u"]) for r in rows]
    mask = np.arange(max(length))[:, None] < length
    u, q = np.zeros(mask.shape), np.zeros(mask.shape)
    for i, r in enumerate(rows):
        u[:length[i], i], q[:length[i], i] = r["u"][:, 0], r["q"]
    return u, q, mask


def choose(bank, cost, mode, first):
    """Use only R7 costs and 51 through its tenth interval."""
    near = np.flatnonzero(cost <= 1.25*cost.min())
    by_cost = near[np.argsort(cost[near], kind="stable")]
    y = arm.simulate(first["u"][:11, :1], bank[by_cost], mode)[:, :, 0]
    loss = np.diff(y-first["q"][:11, None], axis=0)**2
    return dict(frozen=by_cost[0], pattern=by_cost[loss[6:].sum(0).argmin()],
                opening=by_cost[loss.sum(0).argmin()])


def labels(x):
    v = np.diff(x, axis=0)
    opposite = (v[1:]*v[:-1] < 0) & (abs(v[1:]) >= 2) & (abs(v[:-1]) >= 2)
    return np.where(opposite, np.sign(v[1:]), 0)


def assess(rows, y, bias=0.):
    events, extra, tails, openings = [], [], [], []
    quiet = regress = 0
    for j, r in enumerate(rows):
        q = r["q"]
        p = np.floor(y[:len(q), j]+.5+bias).astype(int)
        a, b = labels(q), labels(p)
        still = r["hold"][:-1] & (np.diff(q) == 0)
        quiet += int(still.sum())
        regress += int((still & (abs(np.diff(p)) >= 2)).sum())
        start = np.flatnonzero(r["write"])[-1]
        tails.append([r["id"], start, abs(np.diff(q[start:])).sum(), abs(np.diff(p[start:])).sum()])
        openings.append([r["id"], np.diff(q[6:11]), np.diff(p[6:11])])
        for i in np.flatnonzero((a != 0) | (b != 0))+1:
            def legs(x):
                return np.diff(x[i-2:i+3]) if 2 <= i < len(x)-2 else None
            observed, predicted = legs(q), legs(p)
            match = a[i-1] == b[i-1]
            strong = False
            if match and observed is not None:
                difference = (observed-predicted).reshape(2, 2).sum(axis=1)
                strong = bool((abs(difference) <= [2, 1]).all())
            item = dict(id=r["id"], read=i, hold=r["hold"][i], wrote=r["write"][i],
                        actual=observed, model=predicted, match=match, strong=strong)
            if a[i-1]:
                events.append(item)
            if b[i-1] and not match:
                extra.append(item)
    key = lambda e: [e["id"], int(e["read"])]
    return dict(events=events, extra=extra, tails=tails, openings=openings, quiet=quiet,
                moving_on_quiet=regress, hits=[key(e) for e in events if e["match"]],
                strong=[key(e) for e in events if e["strong"]], false=[key(e) for e in extra],
                false_held=[key(e) for e in extra if e["hold"]])


def envelope(rows, commands, bank, cost, mode):
    """Retrospective bank support only. Never returns a parameter choice."""
    batches = []
    for start in range(0, len(bank), 2048):
        y = arm.simulate(commands, bank[start:start+2048], mode)
        y = np.floor(y+.5).astype(int)
        hits, strong, false = {}, {}, np.zeros(y.shape[1], int)
        for j, r in enumerate(rows):
            q = r["q"]
            a = labels(q)
            p = y[:len(q), :, j]
            b = labels(p)
            false += ((b != a[:, None]) & (b != 0)).sum(axis=0)
            for i in np.flatnonzero(a)+1:
                name = f'{r["id"]}/{i}'
                hits[name] = b[i-1] == a[i-1]
                incoming = abs(p[i]-p[i-2]-(q[i]-q[i-2])) <= 2
                outgoing = abs(p[i+2]-p[i]-(q[i+2]-q[i])) <= 1
                strong[name] = hits[name] & incoming & outgoing
        for d in (hits, strong):
            d["both"] = d["51/8"] & d["52/8"]
        batches.append(dict(**hits, **{"strong_"+k:v for k, v in strong.items()}, false=false))
    values = {k:np.concatenate([d[k] for d in batches]) for k in batches[0]}
    false = values.pop("false")
    def stats(mask):
        return dict(n=mask.sum(), minimum=cost[mask].min() if mask.any() else None,
                    least_extra=false[mask].min() if mask.any() else None)
    return {k:dict(all=stats(v), near=stats(v & (cost <= cost.min()*1.25))) for k,v in values.items()}


def grade(rows, y):
    return {str(bias):dict(first=assess(rows[:1], y[:, :1], bias),
                           later=assess(rows[1:], y[:, 1:], bias)) for bias in (0., -.49, .49)}


def main():
    start = process_time()
    raw = desk.recorded()
    rows = list(samples(raw))
    assert [r["id"] for r in rows] == list(range(41, 59))
    prior = json.loads(gzip.decompress(PRIOR.read_bytes()))
    paths = [Path(__file__), ROOT/"PROTOCOL.md", PRIOR,
             *(Path(m.__file__) for m in (arm, desk, relaxing_shoulder))]
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in paths}
    pins[desk.SOURCE] = sha256(raw.encode()).hexdigest()
    assert pins[desk.SOURCE] == prior["pins"][desk.SOURCE]
    assert pins[str(ROOT/"PROTOCOL.md")] == LOCK
    training, later = pack(rows[:10]), rows[10:]
    u = pack(later)[0]
    result = dict(pins=pins, names=arm.NAMES, rows=later, models={})
    reference = np.array([prior["fits"]["no_friction"][0]])
    result["cl1661"] = grade(later, relaxing_shoulder.simulate(u, reference)[:, 0])
    for mode in arm.MODES:
        bank, cost = arm.search(*training, mode)
        selected = choose(bank, cost, mode, later[0])
        data = dict(n=len(cost), near=(cost <= 1.25*cost.min()).sum(), fit={})
        for name, ix in selected.items():
            p = bank[ix:ix+1]
            y = arm.simulate(u, p, mode)[:, 0]
            record = dict(index=ix, p=p[0], cost=cost[ix], y=y, score=grade(later, y))
            if mode in ("capture", "fixed"):
                erased = p.copy()
                erased[:, arm.NAMES.index("restitution")] = 0.
                record["erase"] = grade(later, arm.simulate(u, erased, mode)[:, 0])
            data["fit"][name] = record
        data["support"] = envelope(later, u, bank, cost, mode)
        result["models"][mode] = data
        print(mode, process_time()-start, flush=True)
    result["cpu"] = process_time()-start
    with (ROOT/"results.json.gz").open("xb") as f:
        content = json.dumps(result, default=lambda x:x.tolist(), allow_nan=False).encode()
        f.write(gzip.compress(content, mtime=0))


if __name__ == "__main__":
    main()
