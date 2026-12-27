"""CL1844. Public pitch rate cap and matched comparisons, independent of the simulator."""
import math

import numpy as np

ROLES = ("ordinary", "response", "fixed", "reverse", "late")
ALL = ROLES + ("ordinary_frozen", "response_frozen")


def upward_cap(role, h, ratio, body):
    """Maximum requested upward rate in counts per read before existing limits."""
    if role not in ROLES:
        raise ValueError(role)
    if role == "ordinary" or ratio == .55 or ratio >= .71:
        return 8
    b = min(1., max(0., sum(body)/3.))
    center = {"response": .5-2*b, "fixed": -.5, "reverse": 2*b-1.5, "late": -2.5}[role]
    return math.floor(8.5-7*math.exp(-.5*((h-center)/1.15)**2))


def signature(tape):
    """Per-joint lower and upper excursion, absolute path and final command."""
    return np.stack([tape.min(0), tape.max(0), abs(np.diff(tape, axis=0)).sum(0), tape[-1]])


def contrast(rows, role, reference):
    """Paired effects among changed actions with two eligible encounters each."""
    changed, exact, results = [], [], {}
    for row in rows:
        a, b = (row["trials"][name] for name in (reference, role))
        if np.array_equal(a["pitch"], b["pitch"]):
            continue
        changed.append(row)
        if np.array_equal(a["signature"], b["signature"]):
            exact.append(row)
    for label, population in (("changed", changed), ("exact", exact)):
        pairs, seeds = [], []
        for row in population:
            a, b = (row["trials"][name] for name in (reference, role))
            if a["encounters"] is not None and b["encounters"] is not None:
                seeds.append(row["seed"])
                pairs.append([a["encounters"], b["encounters"]])
        data = dict(n=len(population), seeds=seeds)
        if pairs:
            x = np.array(pairs)
            delta = x[:, 1]-x[:, 0]
            data.update(mean=x.mean(0), median_change=np.median(delta, axis=0),
                        improved=(delta > 1.e-6).sum(0), worse=(delta < -1.e-6).sum(0))
        results[label] = data
    return results


def summarize(rows):
    stats = {}
    for role in ALL:
        trials = [r["trials"][role] for r in rows]
        counts = np.asarray([t["n"] for t in trials])
        reference = "ordinary_frozen" if role.endswith("_frozen") else "ordinary"
        baseline = np.asarray([r["trials"][reference]["n"] for r in rows])
        d = counts-baseline
        groups = sorted({r["group"] for r in rows})
        effects = np.array([sum(v for r, v in zip(rows, d, strict=True) if r["group"] == g)
                            for g in groups])
        totals = {k: sum(t[k] for t in trials) for k in ("n", "high", "floor", "strong", "rises")}
        totals.update(first=sum(t["n"] for t, r in zip(trials, rows, strict=True) if not r["slot"]),
                      offers=len(rows), median=np.median(counts), counts=counts,
                      through=[int((counts >= i).sum()) for i in (1, 2, 3, 4, 8)],
                      gained=d.clip(min=0).sum(), lost=(-d).clip(min=0).sum(), groups=effects,
                      omit=d.sum()-effects.max(initial=0), displaced=((counts == 0) & (baseline > 0)).sum())
        movement = [t["motion"] for t in trials if t["motion"]]
        totals.update(active=len(movement), tails=sum(t["tail_frames"] == 15 for t in movement),
                      worst_tail=max((t["tail"] for t in movement), default=None))
        for mode in ("measured", "issued"):
            eligible = [t for t in movement if t[mode]["axes"]["arm"]["jerk_per_speed"] is not None]
            metrics = {k: np.average([t[mode]["axes"]["arm"][k] for t in eligible],
                                     weights=[t["length"]-1 for t in eligible]) if eligible else None
                       for k in ("jerk_per_speed", "speed", "jerk")}
            totals[mode] = dict(rapid=sum(t[mode]["rapid"] for t in movement),
                                reversals=sum(t[mode]["axes"]["arm"]["reversals"] for t in movement),
                                **metrics)
        stats[role] = totals
    return stats


def decision(panels, combined, exact):
    a, b = combined["ordinary"], combined["response"]
    primary = all(x["response"]["n"] >= x["ordinary"]["n"] for x in panels.values())
    primary &= (b["omit"] > 0 and not b["displaced"] and b["floor"] >= a["floor"] and
                b["strong"] >= a["strong"] and b["measured"]["rapid"] <= a["measured"]["rapid"])
    attribution = all(b["n"] > combined[k]["n"] for k in ("fixed", "reverse"))
    mechanism = (exact["n"] >= 8 and bool(exact["seeds"]) and not b["displaced"]
                 and exact["median_change"][3] >= 3.)
    route = "pilot" if primary else ("mechanism" if mechanism else "stop")
    return dict(route=route, response_beats_controls=bool(attribution))
