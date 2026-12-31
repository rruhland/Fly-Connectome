"""Paired attribution and agreement across simulated recovery responses."""
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
from time import process_time

import numpy as np

from . import reverse_load140 as plan
from . import clock_power132_score as audit

LAWS = ("base", "more", "less")
MODES = ("carry", "reset")
COUNTS = (1, 2, 3, 4, 8)


def load(stem):
    files = json.loads((plan.ROOT/f"{stem}.json").read_bytes())
    for group in files["runs"]:
        with gzip.open(plan.ROOT/group["name"]) as src:
            encoded = src.read()
        assert sha256(encoded).hexdigest() == group["content"]
        rows = json.loads(encoded)
        assert len(rows) == group["offers"] and sum(r["reads"] for r in rows) == group["reads"]
        yield from rows


def counts(rows):
    return [sum(r["power"] >= k for r in rows) for k in COUNTS]


def compare(rows, baseline):
    if [(r["i"], r["j"], r["start"]) for r in rows] != [
            (r["i"], r["j"], r["start"]) for r in baseline]:
        raise ValueError("unmatched offers")
    left = np.array([r["power"] for r in rows])
    right = np.array([r["power"] for r in baseline])
    def at(k):
        change = (left >= k)*1 - (right >= k)*1
        groups = change.reshape(-1, 8).sum(1)
        return dict(gain=np.flatnonzero(change > 0).tolist(), loss=np.flatnonzero(change < 0).tolist(),
                    net=int(change.sum()), first=int(change[::8].sum()), second=int(change[1::8].sum()),
                    omit_best=int(change.sum()-groups.max()), by_room=groups.tolist())
    return dict(earned=[at(k) for k in COUNTS],
                changed_issues=sum(a["receipts"] != b["receipts"] for a, b in zip(rows, baseline, strict=True)),
                changed_readbacks=sum(a["positions"] != b["positions"] for a, b in zip(rows, baseline, strict=True)),
                changed_paths=sum(a["dense_hash"] != b["dense_hash"] for a, b in zip(rows, baseline, strict=True)))


def summary(rows):
    data = audit.summary(rows)
    m = data["motion"]
    # Commands and feedback outside other recorded margins can still occur.
    data.update(first_counts=counts(rows[::8]), second_counts=counts(rows[1::8]),
                positive_step_over_8=sum(bool(r["receipts"]) and
                        np.diff(r["receipts"], axis=0, prepend=np.zeros((1, 3))).max().item() > 8 for r in rows),
                selected=dict(speed_jerk_ratio=m["average"], quick_turns=m["abrupt"],
                              early_mm=m["hold"]["face_mm"], later_mm=m["later"]["face_mm"]))
    return data


def grade(groups):
    out = {}
    for law in (*LAWS, "bounded"):
        carry, reset = (groups[law, mode] for mode in MODES)
        learn = compare(carry, reset)
        effects = [r["effect"] for r in carry if r["effect"] is not None]
        assert len(effects) == learn["changed_issues"]
        assert all(a["dense_hash"] == b["dense_hash"] for a, b in zip(carry[::8], reset[::8], strict=True))
        learn["measured_after_issue"] = sum(v["measured"] is not None for v in effects)
        out[law] = {tag: summary(groups[law, tag]) for tag in MODES}
        out[law]["learn"] = learn
        if law != "base":
            out[law]["relative"] = {tag: compare(groups[law, tag], groups["base", tag]) for tag in MODES}
    out["agreement"] = {}
    for mode in MODES:
        matrix = np.array([[r["power"] for r in groups[law, mode]] for law in LAWS])
        out["agreement"][mode] = dict(all=[int(np.sum(matrix.min(0) >= k)) for k in COUNTS],
                                      any=[int(np.sum(matrix.max(0) >= k)) for k in COUNTS],
                                      change=np.flatnonzero(np.ptp(matrix, axis=0)).tolist())
    return out


def summarize():
    start = process_time()
    data = defaultdict(lambda: defaultdict(list))
    checks = Counter()
    for stem in ("runs", "bounded"):
        for r in load(stem):
            group = data[r["height"], r["rate"]][r["law"], r["mode"]]
            assert (r["i"], r["j"]) == divmod(len(group), 8)
            before = group[-1]["after"] if r["j"] else [0]*10
            assert r["before"] == before
            if not r["eligible"] or r["mode"] == "reset":
                assert r["after"] == before
            if stem == "bounded":
                assert not plan.outside(r["demand"], [18, 28, 28])
            group.append(r)
            checks["offers"] += 1
            checks["reads"] += r["reads"]
            checks["dense_replays"] += 3 if stem == "bounded" else 1
            checks["eligible"] += int(r["eligible"])
    assert len(data) == 6 and all(len(v) == 8 and all(len(rows) == 64 for rows in v.values())
                                  for v in data.values())
    result = {}
    for key, histories in sorted(data.items()):
        label = f"{key[0]}_{key[1]}"
        result[label] = grade(histories)
        print(label, *(counts(histories[s, "carry"]) for s in (*LAWS, "bounded")), flush=True)
    plan.save(plan.ROOT/"summary.json", dict(data=result, checks=checks, cpu=process_time()-start))


if __name__ == "__main__":
    summarize()
