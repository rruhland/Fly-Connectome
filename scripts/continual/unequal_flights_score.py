"""CL1706. Screen every native phase pair under the alternating flight model."""
from hashlib import sha256
from pathlib import Path
from time import process_time
import gzip
import json
import numpy as np

from . import unequal_flights as motion
from .unequal_flights import END, patch, cycle

ROOT = Path("artifacts/cl1706_unequal_flights")
LOCK = "c036c232b980d2dd2bd360f28af9fa344c23f03c8e4d05dafb337a9495930d0a"
AT, NEXT = np.indices((len(END), len(END))).reshape(2, -1)
NODES, BLEND = motion.interpolation()
COLUMNS = ("period", "start2", "i", "j", "n", "m", "weight", "need", "center", "bonus", "solved")


def grid(total, k):
    n = k+END[NEXT]-END[AT]
    m = total-n
    mask = (n >= 4.-1.e-9) & (m <= 18.+1.e-9) & (n <= m+1.e-9)
    w, need, low, high = motion.weights(n, m)
    return n, m, mask, w, need, mask & (low <= high+1.e-12)


def panels(table):
    _, _, i, j, n, m = table.T[:6]
    equal = abs(m-n) < 1.e-9
    return dict(all=np.ones(len(n), bool), equal=equal, unequal=~equal,
                locked=(i == j) & ~equal, shifted=(i != j) & ~equal, full=m-n >= 1.-1.e-9)


def block(total, k, solver, center, omega):
    n, m, mask, w, need, valid = grid(total, k)
    if not valid.any():
        return np.empty((0, len(COLUMNS))), int(mask.sum())
    cost = w[:, None]*center[0, AT]+(1-w[:, None])*center[k, NEXT]
    bonus = .05*(w*omega[AT]+(1-w)*omega[NEXT])
    y, exact = solver.solve(cost[NODES])
    upper = solver.bound(cost, BLEND@y)
    upper[NODES] = exact
    solved = np.zeros(len(n), bool)
    solved[NODES] = True
    # First pass tightens any unresolved case. Finalists are checked globally later.
    hit = np.flatnonzero(valid & (upper+bonus >= need) & ~solved)
    if len(hit):
        _, upper[hit] = solver.solve(cost[hit])
        solved[hit] = True
    data = np.column_stack([np.full(len(n), total), np.full(len(n), k), AT, NEXT, n, m,
                            w, need, upper, bonus, solved])[valid]
    return data, int(mask.sum()-valid.sum())


def finalists(p, data):
    # Re-solve the nominal top candidate until it is direct in every comparison.
    solvers = {}
    for keep in panels(data).values():
        ids = np.flatnonzero(keep)
        for which in ("center", "rotation", "margin"):
            while True:
                _, _, _, _, _, _, _, need, center, bonus, direct = data[ids].T
                score = dict(center=center/need, rotation=(center+bonus)/need, margin=center+bonus-need)
                idx = ids[np.argmax(score[which])]
                if data[idx, -1]:
                    break
                total, k, i, j = data[idx, :4].astype(int)
                w = data[idx, 6]
                if total not in solvers:
                    solvers[total] = motion.Support(p, total), motion.matrix(p, total)[0]
                model, speeds = solvers[total]
                cost = w*speeds[0, i]+(1-w)*speeds[k, j]
                _, value = model.solve(cost[None])
                data[idx, 8], data[idx, -1] = min(data[idx, 8], value[0]), 1
    return sum(s.calls for s, _ in solvers.values()), max((s.gap for s, _ in solvers.values()), default=0.)


def summary(data):
    _, _, _, _, _, _, _, need, center, bonus, direct = data.T
    def best(values):
        idx = np.argmax(values)
        assert direct[idx]
        return dict(value=values[idx], case=data[idx])
    return dict(n=len(data), solved=int(direct.sum()), open=int((center+bonus >= need).sum()),
                center=best(center/need), rotation=best((center+bonus)/need),
                margin=best(center+bonus-need))


def study(p):
    tables, timings = [], []
    for total in range(8, 37):
        solver = motion.Support(p, total)
        center, omega = motion.matrix(p, total)
        skipped = 0
        for k in range(max(4, total-18), total//2+2):
            table, lost = block(total, k, solver, center, omega)
            tables.append(table)
            skipped += lost
        timings.append(dict(total=total, calls=solver.calls, gap=solver.gap, infeasible=skipped))
    data = np.concatenate(tables)
    extra = finalists(p, data)
    groups = {key:summary(data[mask]) for key, mask in panels(data).items()}
    return dict(rows=data, timing=timings, extra=extra, summary=groups)


def main():
    start = process_time()
    paths = [ROOT/"PROTOCOL.md", cycle.PREFIX, Path(__file__), Path(__file__).with_name("fast_impact.cpp"),
             *(Path(m.__file__) for m in (cycle, patch, motion))]
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in paths}
    assert pins[str(ROOT/"PROTOCOL.md")] == LOCK
    roster = [r for r in json.loads(cycle.PREFIX.read_bytes())["rows"] if r["offer"] == 0]
    reports = []
    for r in roster:
        d = study(np.array(r["params"]))
        results = dict(seed=r["seed"], **d)
        payload = json.dumps(results, allow_nan=False, default=lambda x:x.tolist()).encode()
        with (ROOT/f'{r["seed"]}.json.gz').open("xb") as f:
            f.write(gzip.compress(payload, compresslevel=4, mtime=0))
        reports.append({key:value for key,value in results.items() if key != "rows"})
        s = d["summary"]["all"]
        print(r["seed"], s["n"], s["open"], s["rotation"], process_time()-start, flush=True)
    info = dict(pins=pins, cases=reports, columns=COLUMNS, cpu=process_time()-start)
    with (ROOT/"results.json").open("x") as f:
        json.dump(info, f, default=lambda x:x.tolist(), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
