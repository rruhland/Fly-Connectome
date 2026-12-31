"""Offline CL2129 measurements. No simulator, renderer, device or command path."""
from collections import Counter
from statistics import median

import numpy as np

from . import field_proof129 as observer

FREE = ("drop", "open", "follow")


def approved(check, fields=("side", "wrist")):
    return all(check[k] and observer.Footprint(**check[k]).passes() for k in fields)


def split(rows):
    """Count at most one cue per offer, including those without either mark."""
    result = {}
    for scene in sorted({r["scene"] for r in rows}):
        group = [r for r in rows if r["scene"] == scene]
        counts = Counter(n=len(group))
        for r in group:
            if not r["registered"]:
                counts["unregistered"] += 1
                continue
            passing = r["checks"]
            if passing:
                origin = r["paired"]-passing[0]["time"]
                assert abs(origin+7./30) < 1e-9
                ids = [k for k, c in enumerate(passing) if approved(c)]
                assert all(c["passed"] == approved(c) for c in passing)
                if r["cue"] is not None:
                    assert ids == [len(passing)-1]
                    assert abs(r["cue"]-origin-passing[-1]["time"]) < 1e-8
                else:
                    assert not ids
            target = r.get("first") if scene in FREE else None
            for key in ("paired", "cue"):
                if r.get(key) is not None:
                    counts[key] += 1
                    if target and r[key] < target:
                        counts["early_"+key] += 1
            if r["cue"] and r["cue"] > r["paired"]+1e-9:
                counts["later"] += 1
            for field in ("side", "wrist"):
                counts[field] += any(approved(c, (field,)) for c in passing)
        result[scene] = counts
    return result


def decide(rows):
    free = Counter()
    visible = Counter()
    hidden = Counter()
    for scene, stats in split(rows).items():
        if scene in FREE:
            free.update(stats)
        elif scene == "unseen":
            hidden.update(stats)
        else:
            visible.update(stats)
    passed = (free["early_paired"] > 0 and visible["paired"] > 0 and
              free["early_cue"]*3 >= 2*free["early_paired"] and
              visible["cue"]*2 <= visible["paired"])
    return dict(free=free, visible=visible, hidden=hidden, passed=passed)


def timing(rows):
    result = {}
    times = [v for a in rows for v in a["timings"]]
    for label in sorted({v[0] for v in times}):
        z = np.array([v[1:] for v in times if v[0]==label])/1e6
        stats = np.percentile(z, [50, 95, 99, 100], axis=0)
        result[label] = dict(n=len(z), thread_ms=stats[:, 0].tolist(),
                             wall_ms=stats[:, 1].tolist(), over_5_ms=int(sum(z[:,1]>5.)),
                             over_10_ms=int(sum(z[:,1]>10.)))
    return result


def passive(rows):
    stats = {}
    for key in ("paired","cue"):
        lead = [(a["first"]-a[key])*1000. for a in rows if a.get("first") and a.get(key)]
        if lead:
            stats[key] = dict(n=len(lead), median_ms=median(lead),
                              min_ms=min(lead), max_ms=max(lead))
    return stats


def compare(scenes):
    from .field_proof129_second import signal
    groups = {}
    for name, (initial, second) in scenes.items():
        assert len(initial)==len(second)==48
        by_case = {}
        for r, s in zip(initial, second, strict=True):
            assert (r["scene"],r["j"])==(s["scene"],s["j"])
            counts = by_case.setdefault(r["scene"], Counter())
            counts["n"]+=1
            if r.get("paired") is not None:
                counts["paired"]+=1
            early, late = signal(s)
            when = min((t for t in (early, late) if t is not None), default=None)
            if late is not None:
                counts["late_only"] += 1
            if when is None:
                continue
            counts["cues"] += 1
            counts["early" if when==early else "fallback"] += 1
            if r["scene"] not in FREE:
                continue
            if when < s["hits"][0]:
                counts["before_first"] += 1
            if len(s["hits"])<2:
                counts["without_second"] += 1
            elif when < s["hits"][1]:
                counts["before_second"] += 1
            else:
                counts["past_second"] += 1
        groups[name] = by_case
    a = groups["pilot"]
    free,visible,hidden = Counter(),Counter(),Counter()
    for room, results in groups.items():
        if room=="pilot":
            continue
        for k,v in results.items():
            bucket = free if k in FREE else hidden if k=="unseen" else visible
            bucket.update(v)
    passed = (a["drop"]["before_first"] >= 6 and all(c["cues"]<=1 for name,c in a.items() if name!="drop")
              and 2*visible["cues"]<visible["paired"] and 3*(free["cues"]-free["past_second"])>=2*free["n"])
    return dict(by_scene=groups, free=free, visible=visible, hidden=hidden, passed=passed)
