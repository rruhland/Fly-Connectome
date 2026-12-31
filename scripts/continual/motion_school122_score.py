"""Summaries of the synchronized histories. Pure scoring functions require no simulator."""
from collections import Counter
from pathlib import Path
from statistics import median
import sys
from time import process_time

import numpy as np


def count(rows, index=1):
    s = [r["scores"][index] for r in rows]
    return dict(n=len(s), active=sum(bool(r["active"]) for r in rows),
                histogram=Counter(s), reached=[sum(x >= n for x in s) for n in (1, 2, 3, 4, 8)],
                total=sum(s), median=median(s), best=max(s))


def summary(rows, names):
    def mean(key):
        return np.mean([r[key] for r in rows], axis=0).tolist()
    def speed(key):
        x = [r[key] for r in rows if r[key] is not None]
        return [len(x), median(x) if x else None]
    errors = [r["lesson"] for r in rows if r["lesson"]]
    n = sum(r["n"] for r in errors)
    mae = sum(sum(r["abs_error"]) for r in errors)/max(1, 3*n)
    windows = {k: count([r for r in rows if a <= r["j"] < b])
               for k, a, b in (("first", 0, 1), ("second", 1, 2), ("later", 1, 8),
                               ("initial", 0, 4), ("middle", 4, 6), ("restored", 6, 8))}
    return dict(all=count(rows), windows=windows, small=count(rows, 0), large=count(rows, 2),
                effort=mean("motion"), axes=mean("axes"), held=mean("held"),
                worst_held=max(r["held"] for r in rows), travel=mean("travel"),
                excursion=mean("excursion"), forecast=dict(mae=mae, n=n),
                speed2=speed("speed2"), speed3=speed("speed3"),
                retained=sum(r["retained"] for r in rows), moving=sum(r["moving"] for r in rows),
                reads=sum(r["reads"] for r in rows), active_reads=sum(r["active"] for r in rows),
                retrained=sum(r["train"] for r in errors),
                ending=Counter(r["end"] for r in rows), choice=Counter(names[r["choice"]] for r in rows))


def paired(rows, control, align):
    assert len(rows) == len(control)
    effects, changed = [], []
    for a, b in zip(rows, control, strict=True):
        i, j = a["i"], a["j"]
        assert (i, j) == (b["i"], b["j"])
        x, y = a["scores"][1], b["scores"][1]
        diff = align(a, b)
        if diff:
            assert j
            changed.append([i, j, diff["read"], diff["time"], diff["measured"], x, y])
        else:
            assert x == y
        effects.append((i, x, y))
    def contrast(h):
        groups = Counter()
        delta = []
        for i, x, y in effects:
            d = int(x >= h)-int(y >= h) if h else x-y
            delta.append(d)
            groups[i] += d
        return dict(net=sum(delta), gained=sum(max(0, d) for d in delta),
                    lost=sum(max(0, -d) for d in delta), by_room=list(groups.values()),
                    omit_best=sum(delta)-max(groups.values()))
    return dict(issued=len(changed), measured=sum(c[4] is not None for c in changed),
                start=contrast(1), pair=contrast(2), triple=contrast(3), total=contrast(None),
                changes=changed)


def score(mode):
    from . import motion_school122_verify as verify
    from .motion_school122_verify import panel, fit, MODES
    started = process_time()
    model, checks = verify.prior.settings(), panel.pins()
    by_role = {k: [] for k in MODES}
    costs, record = 0., Counter()
    files = {Path(__file__), Path(verify.__file__)}
    if mode == "desk":
        record.update(verify.verify_practice(model))
    for i in range(panel.ROOMS[mode]):
        blob = verify.read(mode, i, checks)
        files.add(panel.path(mode, i))
        if mode in ("desk", "render"):
            files.add(verify.prior.ROOT/f"{'proxy' if mode == 'desk' else 'mjpg'}-{i}.json.gz")
        groups, facts = verify.audit(mode, i, blob, model)
        costs += blob["cpu"]
        record.update(facts)
        for role, rows in groups.items():
            by_role[role].extend(rows)
        print("verified", mode, i, record["reads"], round(process_time()-started, 2), flush=True)
    counts = {k: summary(g, panel.NAMES) for k, g in by_role.items()}
    contrasts = {a: {b: paired(by_role[a], rows, verify.align)
                     for b, rows in by_role.items() if a != b}
                 for a in ("table", "calibrated", "cold")}
    for role, stats in counts.items():
        v = stats["all"]
        print(mode, role, v["total"], v["reached"], round(stats["forecast"]["mae"], 3),
              round(stats["held"], 3), flush=True)
    result = dict(counts=counts, paired=contrasts, checks=record, costs=costs,
                  files=fit.pin(files), cpu=process_time()-started)
    fit.write(fit.ROOT/f"{mode}.json", result)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions")
    for label in sys.argv[1:]:
        score(label)
