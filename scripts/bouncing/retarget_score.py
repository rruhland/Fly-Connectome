"""Body 05. Local read-only analysis of the transition to marked LeLab streams."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_servo import AXES, DEG, Response, Retarget
from .servo_score import broken, summary


def candidate(row):
    return (row["action"] == "apply_cartesian" and row.get("route_checkpoints") == 2
            and row["payload"].get("live") and "moving" in row["transitions"])


def observations(row):
    start = row["started_monotonic"]
    for s in row.get("samples", []):
        delay = s["health"]["time_monotonic"] - start
        if 0 < delay <= row["elapsed_seconds"] + .001:
            yield delay, s["positions"]


def cases(old, new):
    if not candidate(old) or not candidate(new) or old["status"] != "retargeted":
        return
    if old["payload"].get("stream_id") != new["payload"].get("stream_id"):
        return
    elapsed = new["started_monotonic"] - old["started_monotonic"]
    if elapsed <= 0 or abs(elapsed - old["elapsed_seconds"]) > .02:
        return
    recent = [(elapsed - t, q) for t, q in observations(old) if .010 <= elapsed-t <= .150]
    if not recent:
        return
    dt, q = min(recent, key=lambda x: x[0])
    for j in AXES:
        prev = old["profile"].get(j, {})
        p = new["profile"].get(j, {})
        if "profile_start_raw" not in p:
            continue
        target, previous = new["targets"][j], old["targets"][j]
        if (previous != new["previous_targets"][j]
                or previous != prev.get("goal_raw") or target != p["goal_raw"]
                or previous == target or abs(target-p["profile_start_raw"]) < 10):
            continue
        start = p["profile_start_raw"]
        w = Retarget(j, start, target, p["goal_speed_raw"], p["acceleration_raw"],
                     p["output_limit_raw"], (start-q[j])/dt, previous)
        for h in (62.5, 125):
            candidates = [(t, pos[j]) for t, pos in observations(new)
                          if abs(t*1000 - h) <= 32 and j in pos]
            if candidates:
                t, observed = min(candidates, key=lambda pair: abs(pair[0]*1000 - h))
                yield h, w, t, observed - start


def pairs(path):
    with path.open(encoding="utf-8-sig") as f:
        rows = [r for r in map(json.loads, f) if r["accepted_at"].startswith("2026-11-06")]
    if any(datetime.fromisoformat(a["accepted_at"]) > datetime.fromisoformat(b["accepted_at"])
           for a, b in zip(rows, rows[1:])):
        raise ValueError("Check action chronology")
    held = False
    for a, b in zip(rows, rows[1:]):
        if not candidate(b):
            continue
        if b["payload"].get("stream_id"):
            held = True
        elif held:
            raise ValueError("Unmarked action after split")
        batch = list(cases(a, b))
        if batch:
            yield held, batch


def evaluate(batches):
    online, cold, wrong, single = (Response() for _ in range(4))
    frozen = None
    groups = defaultdict(list)
    train, counts = Counter(), Counter()
    for held, batch in batches:
        counts["test" if held else "train"] += 1
        if held:
            if frozen is None:
                if not online.n:
                    raise ValueError("No training data")
                frozen = deepcopy(online)
            for h, w, t, actual in batch:
                predictions = dict(online=online.predict(w, t), frozen=frozen.predict(w, t),
                                   cold=cold.predict(w, t), wrong=wrong.predict(w, t),
                                   isolated=single.predict(w.isolated(), t),
                                   velocity=t*w.velocity, zero=0.)
                error = {k: float(abs(v-actual)*DEG) for k, v in predictions.items()}
                direction = "opposed" if w.delta*(w.previous-w.start) < 0 else "other"
                for group in ("all", w.joint, direction):
                    groups[f"{h}/{group}"].append(error)
        elif frozen is not None:
            raise ValueError("Unexpected training after test start")
        learned = set()
        for h, w, t, actual in batch:
            if (w.joint, t) in learned:
                counts["shared_measurements"] += 1
                continue
            learned.add((w.joint, t))
            if held:
                cold.learn(w, t, actual)
            else:
                train[h] += 1
            online.learn(w, t, actual)
            single.learn(w.isolated(), t, actual)
            wrong.learn(broken(w), t, actual)
    for h in (62.5, 125):
        groups[f"{h}/first5"] = groups[f"{h}/all"][:5]
    return dict(actions=dict(counts), training=dict(train),
                mae_deg={k: summary(v) for k, v in sorted(groups.items())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actions", type=Path)
    print(json.dumps(evaluate(pairs(parser.parse_args().actions)), indent=2, allow_nan=False))
