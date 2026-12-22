"""Body 04. Replay a private, local Sandbox calibration export, without hardware."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_body import Body, table_prior
from scripts.continual.bounce_body_score import table
from scripts.continual.bounce_servo import AXES, DEG, Write, Response

MS = 1_000_000
TIMES = (33, 100, 200, 300)


@dataclass
class Segment:
    end: int
    commands: dict
    samples: list = field(default_factory=list)

    def cases(self, cutoff=None):
        for h in TIMES:
            target = self.end + h * MS
            candidates = [(abs(t-target), t, q) for t, q, end in self.samples
                          if abs(t-target) <= 18 * MS and (cutoff is None or end < cutoff)]
            if candidates:
                _, t, q = min(candidates, key=lambda c: c[0])
                for joint, write in self.commands.items():
                    if joint in q:
                        yield h, write, (t-self.end) / 1e9, q[joint] - write.start


def segments(rows, counts):
    caps = {}
    last = current = None
    for row in rows:
        event, req = row["event"], row.get("request", {})
        reg = req.get("register")
        if event == "motion" or (event == "write" and reg == "Goal_Position"):
            if current:
                yield current
            current = None
            if event == "motion" and "error" not in row:
                counts["writes"] += 1
                if last is not None and last[1] <= row["start_ns"] and row["end_ns"]-last[0] <= 75 * MS:
                    commands = {}
                    for j in AXES:
                        if j in req["goals"] and j in last[2]:
                            start, goal = last[2][j], req["goals"][j]
                            if abs(goal-start) >= 10:
                                commands[j] = Write(j, start, goal, req["speeds"][j],
                                                    req["accelerations"][j], caps[j])
                    if commands:
                        current = Segment(row["end_ns"], commands)
                        counts["eligible_writes"] += 1
                        counts["eligible_axes"] += len(commands)
                else:
                    counts["no_recent_position"] += 1
            last = None
        elif event == "read" and "error" not in row and req.get("raw") and row.get("result"):
            if reg == "Torque_Limit":
                caps.update(row["result"])
            elif reg == "Present_Position":
                t = (row["start_ns"] + row["end_ns"]) // 2
                last = t, row["end_ns"], row["result"]
                if current and row["start_ns"] >= current.end and t-current.end <= 318 * MS:
                    current.samples.append((t, row["result"], row["end_ns"]))
    if current:
        yield current


class Archive:
    def __init__(self, root):
        self.root = root
        self.manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))

    def checked(self, name):
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("Invalid archive path")
        digest = sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != self.manifest["files"][name]["sha256"]:
            raise ValueError("Archive checksum mismatch")
        return path

    def read(self, pattern):
        name, = (k for k in self.manifest["files"] if Path(k).match(pattern))
        return json.loads(self.checked(name).read_text(encoding="utf-8-sig"))


def labels(archive, data):
    actions = {a["command_id"]: a for a in archive.read("actions.json")}
    result = {}
    for pair in archive.read("servo-payload-*.json")["matched_joint_trials"]:
        for mode in ("unloaded", "loaded"):
            trial, joint = pair[mode], pair["joint"]
            a = actions[trial["command_id"]]
            start = a["started_monotonic"]
            matches = [s.end for s in data if joint in s.commands and
                       -.001 <= s.end / 1e9 - start <= a["elapsed_seconds"] + .002
                       and s.commands[joint].target == trial["commanded_target_raw"]]
            if len(matches) == 1:
                result[matches[0], joint] = mode
    return result


def native(write, elapsed, joints):
    p = joints[write.joint]["parameters"]
    side = "positive" if write.delta > 0 else "negative"
    limit = p[f"cap200_{side}_speed_ceiling_deg_s"] if write.cap == 200 else None
    return write.profile(elapsed, p[side+"_delay_ms"] / 1000,
                         p["acceleration_ticks_s2_per_raw"], p["speed_scale"],
                         p[side+"_endpoint_offset_ticks"], limit / DEG if limit else np.inf)


def broken(write):
    # Reverse the action only during learning. Prediction inputs stay paired.
    return replace(write, target=2*write.start-write.target)


def fit(data, split):
    warm, wrong = Response(), Response()
    n = Counter()
    for segment in data:
        if segment.end >= split:
            break
        for h, write, elapsed, actual in segment.cases(split):
            warm.learn(write, elapsed, actual)
            wrong.learn(broken(write), elapsed, actual)
            n[h] += 1
    return warm, wrong, n


def evaluate(data, profile, payload):
    split = profile["split_ns"]
    frozen, wrong, training = fit(data, split)
    online, cold = deepcopy(frozen), Response()
    prior, transitions = table_prior(table())
    body = Body(prior)
    z = np.zeros(5)
    body.observe(z, z, z, z)
    groups = defaultdict(list)
    for segment in data:
        if segment.end < split:
            continue
        cases = list(segment.cases())
        for h, w, t, actual in cases:
            ramp = np.sign(w.delta) * min(abs(w.delta), t*w.speed)
            pred = dict(zero=0., ramp=ramp, nominal=w.profile(t, .08),
                        online=online.predict(w, t), frozen=frozen.predict(w, t),
                        cold=cold.predict(w, t), wrong=wrong.predict(w, t))
            if w.joint in profile["joints"]:
                pred["native"] = native(w, t, profile["joints"])
            if h == 33:
                i = AXES.index(w.joint)
                u = z.copy()
                u[i] = np.deg2rad(w.delta * DEG)
                pred["table"] = np.rad2deg(body.predict(u)[i]) / DEG
            error = {k: float(abs(v-actual)*DEG) for k, v in pred.items()}
            groups[f"{h}/all"].append(error)
            groups[f"{h}/{w.joint}"].append(error)
            mode = payload.get((segment.end, w.joint))
            if mode:
                groups[f"{h}/{mode}"].append(error)
        for _, write, elapsed, actual in cases:
            online.learn(write, elapsed, actual)
            cold.learn(write, elapsed, actual)
            wrong.learn(broken(write), elapsed, actual)
    for h in TIMES:
        groups[f"{h}/first5"] = groups[f"{h}/all"][:5]
    return dict(table_transitions=transitions, training=dict(training),
                mae_deg={k: summary(v) for k, v in sorted(groups.items())})


def summary(rows):
    if not rows or any(row.keys() != rows[0].keys() for row in rows):
        raise ValueError("Missing or unpaired predictions")
    return dict(n=len(rows), **{k: round(float(np.mean([row[k] for row in rows])), 6)
                               for k in rows[0]})


def score(root):
    source = Archive(root)
    counts = Counter()
    with source.checked("servo-trace.jsonl").open(encoding="utf-8-sig") as f:
        data = list(segments(map(json.loads, f), counts))
    profile = source.read("servo-native-profile-*.json")
    modes = labels(source, data)
    return dict(counts=dict(counts), matched_labels=dict(Counter(modes.values())),
                **evaluate(data, profile, modes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(score(parser.parse_args().archive), indent=2, allow_nan=False))
