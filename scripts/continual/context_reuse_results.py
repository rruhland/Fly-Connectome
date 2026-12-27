"""CL1820. Chronological replay of the two verified choices. No simulator imports."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import context_reuse as motor

ROOT = Path("artifacts/cl1820_context_reuse")


def choose(rows):
    """Replay independent experience in a single history, using only the chosen lesson."""
    banks = {role:motor.Memory([]) for role in motor.ROLES}
    for j, row in enumerate(rows):
        row["choice"] = {}
        for role, memory in banks.items():
            active, source = memory.choose(row["body"], row["origin"], role)
            which = "always" if active else "reset"
            if source is not None:
                assert source < j
            row["choice"][role] = dict(action=which, source=source)
            memory.add(row["body"], row["origin"], row["lesson"][which])


def delta(rows, values):
    groups = sorted({r["history"] for r in rows})
    differences = np.array(values)
    spread = [differences[[r["history"] == j for r in rows]].sum().item() for j in groups]
    return dict(gain=differences.clip(min=0).sum().item(), loss=(-differences).clip(min=0).sum().item(),
                omit=sum(spread)-max(spread), groups=spread)


def movement(active, kind):
    values = [r["motion"][kind] for r in active]
    seconds = sum(v["seconds"] for v in values)
    rapid = sum(v["fast"] for v in values)
    return dict(rapid=rapid, seconds=seconds, rate=rapid/seconds, tail=max(r["tail"] for r in active),
                **{k:np.mean([v[k] for v in values]) for k in ("speed", "jerk_per_speed")})


def summary(rows, role):
    which = [r["choice"][role]["action"] for r in rows]
    records = [r[k] for r, k in zip(rows, which, strict=True)]
    active = [r for r in records if r["motion"]]
    n = np.array([r["n"] for r in records])
    old = np.array([r["reset"]["n"] for r in rows])
    out = dict(count=len(rows), selected=which.count("always"), active=len(active), scores=n,
               diff=delta(rows, n-old), displaced=[r["seed"] for j, r in enumerate(rows) if not n[j] and old[j]],
               median=np.median(n), through=[int((n >= k).sum()) for k in (1, 2, 3, 4, 8)],
               **{k:sum(d[k] for d in records) for k in ("n", "high", "height", "floor", "strong")})
    if active:
        out.update({k:movement(active, k) for k in ("measured", "issued")})
    out["first"] = {}
    for k in ("speed", "rise"):
        y, x = (np.array([1000*r["contacts"][0][k] for r in group])
                for group in (records, [r["reset"] for r in rows]))
        out["first"][k] = dict(mean=y.mean(), median=np.median(y), changed=int((abs(y-x) > 1.e-6).sum()),
                               delta=delta(rows, y-x))
    own = [r["lesson"][k] for r, k in zip(rows, which, strict=True)]
    out["missing"] = [r["seed"] for j, r in enumerate(rows) if own[j] is None]
    out["correct"] = sum(int(bool(own[j]["ratio"] < .69) == (r["level"] < .7))
                         for j, r in enumerate(rows) if own[j] is not None)
    out["failure_read"] = sum(y is not None and not score for y, score in zip(own, n, strict=True))
    return out


def intervention(rows):
    rows = [r["authority"] for r in rows]
    out = {}
    for kind in ("reset", "height", "power"):
        t = [r["rows"][kind] for r in rows]
        n, speed, rise = (np.array([r[k] for r in t]) for k in ("n", "speed", "rise"))
        out[kind] = dict(speed=1000*speed[:, 1].mean(), rise=1000*rise[:, 1].mean(),
                         low_rise=1000*rise.min(1).mean(), n=n[:, 1].sum(), floor=n.min(1).sum(),
                         through=[int((n[:, 1] >= k).sum()) for k in (1, 2, 3)])
    best = np.array([r["rise"]-r["rows"]["reset"]["rise"][1] for r in rows])*1000
    out.update(favorable=sum(r["favorable"] for r in rows), total=len(rows)*512,
               any=sum(int(r["favorable"] > 0) for r in rows), ceiling=sum(r["any"] for r in rows),
               negligible=int((best < 1.).sum()), best=np.percentile(best, [25, 50, 75]))
    return out


def panel(histories):
    length = len(histories[0])
    assert length in (4, 6)
    change = 2 if length == 4 else 3
    for g, history in enumerate(histories):
        assert len(history) == length
        for j, row in enumerate(history):
            assert row["i"] == g*length+j
            row.update(history=g, stage=j)
        choose(history)
    rows = [r for history in histories for r in history]
    parts = dict(all=rows, first=rows[::length], second=rows[1::length], change=rows[change::length],
                 restore=rows[length-1::length], later=[r for r in rows if r["stage"]],
                 repeat=[r for r in rows if r["stage"] not in (0, change, length-1)],
                 weak=[r for r in rows if r["level"] < .7], lively=[r for r in rows if r["level"] > .7])
    data = {name:{role:summary(part, role) for role in motor.ROLES} for name, part in parts.items()}
    s = data["all"]
    c, base = s["carry"], s["reset"]
    passed = (c["diff"]["omit"] >= 2 and not c["displaced"] and c["n"] > max(s[k]["n"] for k in
              ("always", "reverse")) and c["floor"] >= base["floor"] and c["strong"] >= base["strong"]
              and c["measured"]["rapid"] <= base["measured"]["rapid"])
    tests = {k:intervention(parts[k]) for k in ("weak", "lively")} if length == 6 else {}
    log = [{k:r[k] for k in ("seed", "stage", "history", "level", "choice", "first", "lesson")} for r in rows]
    return dict(stats=data, log=log, passes=passed, authority=tests,
                different=sum(r["first"] is not None for r in rows),
                early=sum(r.get("before_collision", False) for r in rows),
                envelope=sum(max(r["always"]["n"], r["reset"]["n"]) for r in rows),
                distinct=[len({tuple(r["body"]+r["origin"]) for r in hist}) for hist in histories])


def main():
    start = process_time()
    inputs = [ROOT/"fit.json", Path(__file__), Path(motor.__file__)]
    data = {}
    cpu = json.loads(inputs[0].read_bytes())["cpu"]
    for key, count in (("original", 9), ("varied", 6)):
        histories = []
        for j in range(count):
            path = ROOT/f"{key}-check-{j}.json.gz"
            inputs.append(path)
            part = json.loads(gzip.decompress(path.read_bytes()))
            for k, h in part["pins"].items():
                assert h == sha256(Path(k).read_bytes()).hexdigest(), k
            cpu += part["cpu"]+part["simulation"]
            if j != 8:
                histories.append(part["rows"])
            else:
                assert [r["i"] for r in part["rows"]] == list(range(48, 52))
        data[key] = panel(histories)
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in inputs}
    data.update(pins=pins, cpu=cpu+process_time()-start)
    with (ROOT/"results.json.gz").open("xb") as f:
        raw = json.dumps(data, allow_nan=False, default=lambda x:x.tolist()).encode()
        f.write(gzip.compress(raw, mtime=0))


if __name__ == "__main__":
    main()
