"""CL1058. Matched skill and actuator contrasts for public pitch histories."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
import time

import numpy as np

ROOT = Path("artifacts/cl1058_desk_crossover")
SCRIPT = Path(__file__).with_suffix(".cjs")
COUNT = 360 / 4096
ACTIVE, HOLD = 16, 8
RIVALS = ("table_other", "bounce_other", "reset", "rotate", "motion")


def window(commands, origin):
    x = (np.asarray(commands) - origin) / COUNT
    assert np.array_equal(x, x.round())
    changed = np.flatnonzero(np.any(x != 0, axis=1))
    if not len(changed):
        return None
    segment = x[changed[0]:changed[0] + ACTIVE]
    assert len(segment) == ACTIVE
    ref = np.zeros(3)
    sent = []
    for desired in segment:
        ref = np.clip(ref + np.clip(desired - ref, -8, 8), -34, 34)
        sent.append((ref * COUNT).tolist())
    assert np.array_equal(np.asarray(sent), segment * COUNT)
    return sent + [sent[-1]] * HOLD


def inputs(files):
    def read(name):
        path = ROOT.parent / name / f"part-{i}.json.gz"
        files.add(path)
        with gzip.open(path) as f:
            return json.load(f)

    checks, table, bounce, targets, seen, silent = [], {}, {}, {}, set(), []
    for i in range(4):
        n = 0
        for k, r in enumerate(read("cl758_table_tool")["records"]):
            u = [t["u"] for t in r["reads"]]
            checks.append(dict(u=u, q=[t["q"] for t in r["reads"]], swap=bool(k % 2)))
            if r["id"] not in seen:
                seen.add(r["id"])
                group = table if n < 2 else targets
                group[r["id"]] = window(u, np.zeros(3))
                n += 1
        assert n > 2
        moving = 0
        for r in read("cl1052_blade_sessions")[:10]:
            assert r["role"] == "nearest"
            u = window([t["issued"][1:4] for t in r["trace"]], r["prefix"]["origin"][1:4])
            if u is None:
                silent.append(r["seed"])
            elif moving < 2:
                bounce[r["seed"]] = u
                moving += 1
        assert moving == 2
    assert len(bounce) == len(table) == 8 and len(checks) == 32
    assert not set(table) & set(targets) and all((*table.values(), *targets.values()))
    data = dict(checks=checks, sources=dict(table=list(table.values()), bounce=list(bounce.values())),
                targets=list(targets.values()))
    ids = dict(table=list(table), bounce=list(bounce), targets=list(targets), silent=silent)
    return data, ids


def masks(u):
    delta = np.diff(u, axis=0, prepend=np.zeros((1, 3)))
    moving = (delta != 0).any(axis=1)
    supported = np.flatnonzero(np.convolve(moving, np.ones(8))[:len(u)])
    assert len(supported) >= 6
    reversal = np.zeros_like(delta, dtype=bool)
    for j, col in enumerate(delta[:ACTIVE].T):
        idx = np.flatnonzero(col)
        flips = np.flatnonzero(np.diff(np.sign(col[idx])))
        if len(flips):
            reversal[idx[flips[0]+1], j] = True
    return dict(first=supported[:1], early=supported[:6], hold=slice(ACTIVE, ACTIVE+6),
                reversal=reversal, wrist=(supported[:6], 2))


def score(u, row):
    y = np.diff(row["q"], axis=0)
    preds = dict(row["predictions"], zero=np.zeros_like(y), motion=np.vstack((np.zeros(3), y[:-1])))
    selections = masks(u)
    stats = {}
    for role, raw in preds.items():
        # Average absolute loss across source episodes, never predictions.
        loss = np.abs(np.asarray(raw).reshape(-1, *y.shape) - y).mean(axis=0)
        stats[role] = {name:float(loss[key].mean()) for name,key in selections.items() if loss[key].size}
    return stats


def summarize(rows):
    roles = rows[0][0].keys()
    result = {}
    for name in ("first", "early", "hold", "reversal", "wrist"):
        valid = [pair for pair in rows if name in pair[0]["reset"]]
        if not valid:
            result[name] = {"n":0}
            continue
        losses = {r:np.array([[order[r][name] for order in pair] for pair in valid]) for r in roles}
        mean = {r:float(a.mean()) for r,a in losses.items()}
        orders = {r:a.mean(axis=0).tolist() for r,a in losses.items()}
        contrasts = {}
        for r,a in losses.items():
            delta = a - losses["bounce"]
            paired = delta.mean(axis=1)
            contrasts[r] = dict(saved=float(delta.mean()), orders=delta.mean(axis=0).tolist(),
                                wins=int(sum(paired>0)), losses=int(sum(paired<0)),
                                omit_best=float(np.sort(paired)[:-1].mean()) if len(paired)>1 else None)
        result[name] = dict(n=len(valid), mae=mean, orders=orders, versus_bounce=contrasts)
    return result


def source_motion(rows):
    """Post hoc check of excitation for an equal number of exchanges."""
    delta = np.diff(np.asarray(rows)[:, :ACTIVE], axis=1, prepend=np.zeros((len(rows),1,3)))
    return dict(rms_deg=np.sqrt((delta**2).mean(axis=(0,1))).tolist(),
                changed_fraction=np.mean(delta != 0, axis=(0,1)).tolist())


def run():
    files = {Path(__file__), SCRIPT, ROOT/"PROTOCOL.md", Path("tests/test_desk_crossover.py")}
    data, ids = inputs(files)
    out = json.loads(subprocess.check_output(["node", SCRIPT], input=json.dumps(data), text=True))
    files.update(map(Path,out["files"]))
    rows = [[score(u,order) for order in pair]
            for u,pair in zip(data["targets"],out["results"],strict=True)]
    summary = summarize(rows)
    delta = summary["early"]["versus_bounce"]
    passed = all(min(*delta[r]["orders"],delta[r]["omit_best"]) > 0 for r in RIVALS)
    for role in ("table","bounce"):
        assert all(order[role]["wrist"] == order[role+"_other"]["wrist"]
                   for pair in rows for order in pair)
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files}
    return dict(passed=passed, ids=ids, checked=len(data["checks"]), node=out["node"], numpy=np.__version__,
                source_motion={name:source_motion(rows) for name, rows in data["sources"].items()},
                reversal_axes=[masks(u)["reversal"].sum().item() for u in data["targets"]],
                summary=summary, by_target=dict(zip(ids["targets"],rows,strict=True)), pins=pins)


if __name__ == "__main__":
    start = time.process_time()
    report = run()
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    report["cpu_seconds"] = time.process_time() - start + usage.ru_utime + usage.ru_stime
    (ROOT/"results.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(report["passed"],report["cpu_seconds"])
