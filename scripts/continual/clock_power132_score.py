"""Paired gains, actual movement and timing under rolling simulation."""
from collections import Counter
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import clock_power132_verify as verify
from .clock_power132_verify import panel, source, ROLES
from .motion_school122_verify import align

ROOT = panel.ROOT


def quality(values):
    if not values:
        return dict(n=0, total=0, median=None, best=0, count=[0]*6, histogram={})
    data = np.array(values)
    return dict(n=len(values), total=int(data.sum()), median=float(np.median(data)),
                best=int(data.max()), count=[int(np.sum(data >= h)) for h in (1, 2, 3, 4, 5, 8)],
                histogram=Counter(str(int(q)) for q in values))


def relative(a, b):
    """An installation is the unit omitted, even for repeated attempts."""
    left = np.array([r["power"] for r in a]).reshape(-1, 8)
    right = np.array([r["power"] for r in b]).reshape(-1, 8)
    def at(k):
        effect = ((left >= k)*1-(right >= k)*1) if k else left-right
        per_room = effect.sum(axis=1)
        return dict(gained=int(np.maximum(effect, 0).sum()), lost=int(-np.minimum(effect, 0).sum()),
                    first=int(effect[:, 0].sum()), second=int(effect[:, 1].sum()),
                    net=int(effect.sum()), omit=int(effect.sum()-per_room.max()), groups=per_room.tolist())
    changes = []
    for x, y in zip(a, b, strict=True):
        assert (x["i"], x["j"]) == (y["i"], y["j"])
        diff = align(x, y)
        if diff is not None:
            changes.append([x["i"], x["j"], diff["read"], diff["measured"], x["power"], y["power"]])
    return dict(issued=len(changes), measured=sum(c[3] is not None for c in changes),
                early=sum(c[1] == 0 for c in changes), changes=changes,
                **{k: at(n) for k, n in zip(("open", "pair", "triple", "four", "eight", "total"),
                                           (1, 2, 3, 4, 8, 0), strict=True)})


def motion(active):
    if not active:
        return {}
    duration = sum(r["duration"] for r in active)
    def quant(items):
        return np.quantile(items, [.5, .90, 1.], axis=0).tolist()
    def held(tag):
        return {k: quant([r[tag][k] for r in active]) for k in active[0][tag]}
    def mean(k):
        return np.mean([r[k] for r in active], axis=0).tolist()
    return dict(samples=sum(r["active_reads"] for r in active), seconds=duration,
        abrupt=np.sum([r["rapid"] for r in active], axis=0).tolist(),
        requested=np.sum([r["commanded"] for r in active], axis=0).tolist(),
        abrupt_s=(np.sum([r["rapid"] for r in active], axis=0)/max(1.e-9, duration)).tolist(),
        axis=mean("axes"), average=mean("motion"), hold=held("hold"), later=held("later"),
        contact_speed=[quant([r["impacts"][n][1] for r in active if len(r["impacts"]) > n])
            if any(len(r["impacts"]) > n for r in active) else None for n in range(1, 5)],
        peak_over=sum(r["peak"] > 0 for r in active),
        over_50=sum(r["peak"] > 16 for r in active),
        **{k: quant([r[k] for r in active]) for k in
           ("peak", "stop", "post", "late", "coast", "rates", "excess")})


def summary(rows):
    def group(predicate):
        return quality([r["power"] for r in rows if predicate(r)])
    active = [r for r in rows if r["active"]]
    before = [r["lead"] for r in active if r["lead"] is not None and r["lead"] > 0.]
    return dict(all=quality([r["power"] for r in rows]),
        low=quality([r["scores"][0] for r in rows]), high=quality([r["scores"][2] for r in rows]),
        cut=quality([r["cut"] for r in rows]), first=group(lambda r: r["j"] == 0),
        second=group(lambda r: r["j"] == 1), later=group(lambda r: r["j"] >= 1),
        initial=group(lambda r: r["j"] < 4), middle=group(lambda r: 4 <= r["j"] <= 5),
        restored=group(lambda r: r["j"] >= 6), constant=group(lambda r: r["i"] < 4),
        variable=group(lambda r: r["i"] >= 4), start_ms=(
            np.quantile([1000.*r["start"] for r in active], [.1, .5, .9]).tolist() if active else None),
        active=len(active), ends=Counter(r["end"] for r in rows), before_second=len(before),
        lead_ms=np.quantile(before, [.1, .5, .9]).tolist() if before else None,
        after_second=int(sum(r["lead"] is not None and r["lead"] <= 0 for r in active)),
        updated=sum(r["updated"] for r in rows), changed_clock=sum(r["substituted_timing"] for r in active),
        extended=sum(r["extended"] for r in active), valid=sum(r["eligible"] for r in active),
        motion=motion(active), sequence=[r["power"] for r in rows])


def study(name):
    t = process_time()
    files = {Path(__file__), Path(verify.__file__), Path(verify.shadow.__file__),
             verify.build.PRIOR, verify.build.ACQUIRED, Path(verify.build.__file__),
             Path(__file__).with_name("motion_school122_verify.py")}
    data = {role: [] for role in ROLES}
    checks, cost = Counter(), 0.
    for i in range(panel.COUNTS[name]):
        rows, count, cpu = verify.read(name, i, files)
        for role, group in rows.items():
            data[role].extend(group)
        cost += cpu
        checks.update(count)
        print(name, i, checks["reads"], round(process_time()-t, 2), flush=True)
    results = {role: summary(rows) for role, rows in data.items()}
    contrasts = {k: relative(data["carry"], a) for k, a in data.items() if k != "carry"}
    assert contrasts["reset"]["early"] == 0
    pairs = {k: relative(data[x], data[y]) for k, x, y in (
        ("middle_original", "trained_middle", "original"), ("new_oldrate", "trained_old", "original"),
        ("expand_original", "original_plus", "original"))}
    for k, v in results.items():
        print(name, k, v["all"]["count"], v["all"]["best"], v["active"], flush=True)
    doc = dict(name=name, stats=results, contrasts=contrasts, other=pairs, checks=checks,
               pins=source.delivery.pins(files), simulation=cost, cpu=process_time()-t)
    path = ROOT/f"{name}.json"
    payload = json.dumps(doc, indent=2, sort_keys=True, allow_nan=False, default=lambda x: x.item())+"\n"
    if path.exists():
        old = json.loads(path.read_bytes())
        old["cpu"] = doc["cpu"]
        assert old == json.loads(payload)
    else:
        path.write_text(payload)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("need assertions")
    for arg in sys.argv[1:] or panel.PANELS:
        study(arg)
