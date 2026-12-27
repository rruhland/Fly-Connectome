"""CL1827. Matched motion, measured reversal rates and diagnostic scoring only."""
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from . import cycle_reserve_analysis as audit, cycle_reserve_jerk as energy

ROOT = Path("artifacts/cl1827_pitch_slew")
INDICES = (*range(12), *range(24, 28))


def rates(x):
    """Pitch reversals above 3 degrees/s. Reset signs at each window boundary."""
    v = np.diff(np.asarray(x, float), axis=0)*30
    if v.ndim != 2 or v.shape[1] != 3 or not np.all(np.isfinite(v)) or not len(v):
        raise ValueError("Need a nonempty interval on three pitch joints")
    turns = [audit.motion_quality.reversals(z) for z in v.T]
    return np.array([len(v), *turns, audit.motion_quality.reversals(v.mean(axis=1))])


def frequency(counts):
    intervals, *axes, shared = counts
    seconds = intervals/30
    return dict(seconds=seconds, turns=axes, common=shared, hz=sum(axes)/6/seconds, common_hz=shared/2/seconds)


def periods(pitch):
    """Whole nonoverlapping cycles from one common pitch reversal to the next of like sign."""
    v = np.diff(np.mean(pitch, axis=1))*30
    active = np.flatnonzero(abs(v) > audit.motion_quality.THRESHOLD)
    turns = active[1:][np.diff(np.sign(v[active])) != 0]
    return np.diff(turns[::2]).tolist()


def report(rows, role, channel, full, files):
    summaries = []
    for i, row in enumerate(rows):
        slot = row["slots"][role]
        if slot["onset"] is None:
            continue
        f = ROOT/f"{'prior' if role == 'ordinary' else role}-{i}.json.gz"
        files.add(f)
        raw, = audit.load(f)
        assert raw["seed"] == row["seed"]
        first = slot["onset"]-1
        stop = slot["stop"] if full else min(s["stop"] for s in row["slots"].values())
        x = np.array([r[channel] for r in raw["trace"][16:]])[first:stop+1]
        stats = slot["motion" if full else "matched"]
        assert len(x) == stats["length"]
        m = audit.motion_quality.score(np.arange(len(x))/30, x, audit.motion_quality.AXES)["arm"]
        np.testing.assert_allclose(m["speed"], stats[channel]["axes"]["arm"]["speed"])
        np.testing.assert_allclose(m["jerk"], stats[channel]["axes"]["arm"]["jerk"])
        pitch = x[:, 1:4]
        rapid = [dict(read=first+t, axis=axis, bucket=audit.rapid.bucket(slot, first+t))
                 for t,axis in audit.rapid.events(pitch)]
        assert len(rapid) == stats[channel]["pitch"]
        # Use phase engagement as a common boundary even for ordinary.
        j = row["switch"]
        after = rates(pitch[j:]) if j is not None and j < len(pitch)-1 else np.zeros(5, int)
        summaries.append(dict(seed=row["seed"], rates=rates(pitch), after=after, rapid=rapid,
                              periods=periods(pitch[j:]) if j is not None else [],
                              jerk=energy.split(x, j or 0).sum(axis=0),
                              normalized=m["jerk_per_speed"], raw=m["jerk"]))
    lengths = [n for s in summaries for n in s["periods"]]
    return dict(records=summaries, jerk=sum(s["jerk"] for s in summaries),
                cycles=len(lengths), pooled_hz=30/np.mean(lengths) if lengths else None,
                **{k:frequency(sum(s[k] for s in summaries)) for k in ("rates", "after")})


def compare(group):
    a, b = group["shared"], group["phase"]
    result = {}
    for k in ("raw", "normalized"):
        pairs = [(s["seed"], s[k]-t[k]) for s, t in zip(a["records"], b["records"], strict=True)]
        result[k] = dict(lower=[i for i,d in pairs if d < -1.e-7],
                         higher=[i for i,d in pairs if d > 1.e-7], delta=pairs)
    result["squared_delta"] = a["jerk"]-b["jerk"]
    return result


def augment(rows, files):
    for i, r in enumerate(rows):
        for name, slot in r["slots"].items():
            f = ROOT/f"{'prior' if name == 'ordinary' else name}-{i}.json.gz"
            files.add(f)
            entry, = audit.load(f)
            h = entry["contacts"]
            slot.update(lateral=[c["outgoing"][:2] for c in h], radius=[c["radius"] for c in h])
            positive = [c for c in slot["contacts"] if c[3]>0]
            np.testing.assert_allclose([c[3] for c in positive], [c["time"] for c in h], atol=1.e-7)


def compute():
    files = {Path(x.__file__) for x in (energy, audit, audit.motion_quality, audit.rapid)}
    files.update((Path(__file__), ROOT/"play.json.gz"))
    rows = []
    for i in INDICES:
        path = ROOT/f"check-{i}.json.gz"
        files.add(path)
        item = audit.load(path)["row"]
        assert item["seed"] == 182701+i
        if i < 12:
            rows.append(item)
        else:
            assert item["level"] is None
    augment(rows, files)
    roles = rows[0]["slots"]
    motion = {}
    for label in ("matched", "full"):
        motion[label] = {}
        for channel in ("issued", "measured"):
            values = {k:report(rows, k, channel, label=="full", files) for k in roles}
            motion[label][channel] = dict(roles=values, shared_vs_phase=compare(values))
    contrasts = {k:audit.contrast(rows, "shared", k) for k in roles if k != "shared"}
    roster = [dict(seed=r["seed"], level=r["level"], group=r["group"], switch=r["switch"],
                   hits={k:s["hits"] for k,s in r["slots"].items()},
                   floor={k:s["floor"] for k,s in r["slots"].items()}) for r in rows]
    failures = [[r["seed"], k, s["strict_end_failure"]] for r in rows
                for k,s in r["slots"].items() if s["strict_end_failure"] is not None]
    tails = {k:[r["checks"]["prior" if k=="ordinary" else k]["end"] for r in rows] for k in roles}
    halves = [audit.summarize(rr) for rr in (rows[:6], rows[6:])]
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
    return dict(columns=energy.COLUMNS, pins=pins, roster=roster, contrasts=contrasts,
                motion=motion, authority=audit.authority(rows), after_failure=audit.after_failure(rows),
                halves=halves, totals=audit.summarize(rows), strict_end_failures=failures, tails=tails)


if __name__ == "__main__":
    output = compute()
    with (ROOT/"diagnostics.json").open("x") as f:
        json.dump(dict(output, cpu=time.process_time()), f, default=lambda x:x.tolist(), allow_nan=False)
        f.write("\n")
    print(output["strict_end_failures"])
    for key, column in output["motion"]["matched"].items():
        print(key, column["shared_vs_phase"])
