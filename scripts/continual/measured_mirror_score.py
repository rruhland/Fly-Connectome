"""CL1950. Replay Desk 65 measured pitches under alternative views and ball laws."""
import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import measured_mirror as model
from . import desk_cameras as camera

ROOT = Path("artifacts/cl1950_measured_mirror")
ORIGINAL = "77915331ab61688befa362bd1ccab896e7c7dc11"
DESK = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/"
PINS = {
    "readings": "51d398bea6233bae466690045d460c6696e69ab07e6838a22b85e893bf622720",
    "optical": "a7e384daead46b4610fbd3bc2dbfeda9fc7d6a2a8bd225dc283c314d50ecdce8",
    "attempts": "6439110e041c914da675e3a4b0ce84495cf7e151085394f55caa335954d5eb99",
}
PLAN = "4fe53e0f8431e8a7528759017849554115e66962ed0e14b1dd4c209176ddb3ba"
SOURCES = ("action_identity.cjs", "delayed_contacts.cjs", "cl1461_credit.py",
           "desk_cameras.py", "flexible_desk.py", "sensor_residual.py", "desk_camera_score.py",
           "motion_quality.py", "desk_response.cjs", "execution_memory.cjs", "lag_probe.cjs")
MOTIONS = ("measured", "still", "target", "delayed")
AGES = (10, 40, 70)
SCALES = (.9, 1., 1.1)
TILTS = (0., -4., 4.)
LAWS = (.54, .46, .62)
DEFAULT = (40, 1., 0., False, .54)


def git(path):
    return subprocess.check_output(["git", "show", path])


def pins():
    paths = {}
    for file in SOURCES:
        path = Path("scripts/continual") / file
        data = git(f"{ORIGINAL}:{path}")
        if path.read_bytes() != data:
            raise ValueError(f"Simulation dependency changed {path}")
        paths[str(path)] = sha256(data).hexdigest()
    plan = ROOT / "PROTOCOL.md"
    if sha256(plan.read_bytes()).hexdigest() != PLAN:
        raise ValueError("Protocol changed")
    paths[str(plan)] = PLAN
    for file in (model.__file__, __file__):
        path = Path(file).resolve().relative_to(Path.cwd())
        paths[str(path)] = sha256(path.read_bytes()).hexdigest()
    return dict(desk={DESK+k+".csv": v for k, v in PINS.items()}, files=paths)


def records(name):
    data = git(DESK + name + ".csv")
    if sha256(data).hexdigest() != PINS[name]:
        raise ValueError(f"Archive changed {name}")
    return list(csv.DictReader(StringIO(data.decode("utf-8-sig"))))


@dataclass(frozen=True)
class Record:
    key: int
    motion: model.MeasuredMotion
    requested: np.ndarray
    wrote: np.ndarray
    published_mm: np.ndarray
    end: str

    def replay(self, role):
        if role in ("measured", "delayed"):
            return self.motion
        q = np.zeros_like(self.requested)
        if role == "target":
            q[1:] = self.requested[:-1]
        elif role != "still":
            raise ValueError("Unknown control")
        return model.MeasuredMotion(self.motion.time_s, q)


def motors():
    attempts = records("attempts")
    rows = records("readings")
    if (len(rows) != 413 or [int(a["id"]) for a in attempts] != list(range(41, 59))
            or set(r["id"] for r in rows) != set(a["id"] for a in attempts)):
        raise ValueError("Attempt coverage changed")
    for a in attempts:
        part = [r for r in rows if r["id"] == a["id"]]
        t = np.array([float(r["read_ms"]) for r in part]) / 1000
        q, u = (np.array([[float(r[f"{s}_{d}_deg"]) for d in model.AXES] for r in part])
                for s in ("enc", "cmd"))
        wrote = np.array([int(r["wrote"]) for r in part], dtype=int)
        published = np.array([float(r["lift_mm"]) for r in part])
        if (not np.isfinite(u).all() or not np.isfinite(published).all()
                or not np.isin(wrote, [0, 1]).all() or wrote[0] != 1
                or np.any(np.diff(u, axis=0)[wrote[1:] == 0])):
            raise ValueError("Incomplete pitch history")
        yield Record(int(a["id"]), model.MeasuredMotion(t, q), u, wrote, published, a["end"])


def index_at_least(z, ms, height=5.):
    return next((float(t) for t, y in zip(ms, z, strict=True) if y > height), None)


def arm(r):
    t = r.motion.time_s*1000
    measured, target = (model.kinematics(r.replay(k).pitch_deg)[0][:, 2]*1000
                        for k in ("measured", "target"))
    tracks = dict(measured=measured, target=target, still=np.zeros_like(t))
    start = 0
    holds = []
    for i in range(1, len(t)-1):
        if np.any(r.requested[i] != r.requested[i-1]):
            start = i
            continue
        holds.append(dict(read=i, ms=t[i], age=t[i]-t[start], wrote=r.wrote[i],
                          change_mm=measured[i+1]-measured[i],
                          published_mm=r.published_mm[i+1]-r.published_mm[i],
                          pitch_motion=np.any(r.motion.pitch_deg[i+1] != r.motion.pitch_deg[i])))
    return dict(id=r.key, end=r.end, samples=len(t), holds=holds,
                first_5_ms={k: index_at_least(z, t) for k, z in dict(tracks, published=r.published_mm).items()},
                third_ms=t[3], opening_mm={k: z[:6] for k, z in dict(tracks, published=r.published_mm).items()},
                mae_mm={k: np.mean(abs(z-r.published_mm)) for k, z in tracks.items()},
                worst_mm=max(abs(measured-r.published_mm)))


def arm_summary(rows):
    holds = [h for r in rows for h in r["holds"]]
    def count(items):
        return dict(n=len(items), pitch_changes=sum(h["pitch_motion"] for h in items),
                    wrote=sum(h["wrote"] for h in items),
                    over_mm=sum(abs(h["change_mm"]) > 1 for h in items),
                    published_over_mm=sum(abs(h["published_mm"]) > 1 for h in items),
                    max_mm=max((abs(h["change_mm"]) for h in items), default=None))
    out = {}
    for k in ("measured", "still", "target"):
        times = [r["first_5_ms"][k] for r in rows if r["first_5_ms"][k] is not None]
        errs = [r["mae_mm"][k] for r in rows]
        out[k] = dict(per_activation_mae=np.mean(errs),
                      pooled_mae=np.average(errs, weights=[r["samples"] for r in rows]),
                      first_5_ms=np.median(times) if times else None, reaches=len(times),
                      opening_mm=np.median([r["opening_mm"][k] for r in rows], axis=0))
    return dict(activations=len(rows), samples=sum(r["samples"] for r in rows), controls=out,
                worst_mm=max(r["worst_mm"] for r in rows), all_holds=count(holds),
                late_holds=count([h for h in holds if h["age"] >= 100]),
                retained_profile=count([h for h in holds if not h["wrote"]]))


@dataclass(frozen=True)
class Images:
    stamp_ms: np.ndarray
    read_ms: np.ndarray
    xy: np.ndarray  # dx and upward gap, measured in held radii
    size: np.ndarray

    def lows(self):
        y = self.xy[:, 1]
        return [i for i in range(1, len(y)-1)
                if y[i] < 3.8 and y[i-1] > y[i] < y[i+1]][:2]

    def approach(self):
        y = self.xy[:, 1]
        j = next((i for i in range(1, len(y)) if y[i] <= 5.5 and y[i-1] > y[i]), None)
        if j is None or j < 2 or not y[j-2] > y[j-1] > y[j]:
            return
        keep = np.arange(j-2, j+1)
        if np.isfinite(self.xy[keep]).all():
            return keep


def images():
    rows = records("optical")
    if len(rows) != 225 or set(int(r["id"]) for r in rows) != set(range(51, 59)):
        raise ValueError("Image coverage changed")
    for key in range(51, 59):
        part = [r for r in rows if int(r["id"]) == key]
        def column(name):
            return np.array([float(r[name]) if r[name] else np.nan for r in part])
        t, read = column("frame_ms"), column("read_ms")
        xy = np.stack((column("dx_r"), column("gap_r")), axis=1)
        if (not np.isfinite([t, read]).all() or np.any(np.diff(t) <= 0)
                or np.any(np.diff(read) < 0) or np.any(read < t)
                or np.any(np.isnan(xy[:, 0]) != np.isnan(xy[:, 1]))):
            raise ValueError("Image clock or paired positions invalid")
        yield key, Images(t, read, xy, column("ball_radius_ratio"))


@lru_cache(maxsize=1)
def lens():
    return camera.Rig().table()


def radius(scale):
    cam = lens()
    held = np.array([0., 0., .20])
    return scale*cam.focal*camera.RADIUS / ((held-cam.eye) @ cam.axes[2])


def unproject(xy, scale):
    """Local side camera chart. Invert observed relative radii at x = 0."""
    cam = lens()
    centered = cam.project(np.zeros(3)) - .5*np.array([cam.width-1, cam.height-1])
    uv = centered + xy * radius(scale)*[1., -1.]
    rays = np.column_stack((uv/cam.focal, np.ones(len(uv)))) @ cam.axes
    return cam.eye - cam.eye[0]*rays/rays[:, :1]


def incoming(frames, age_ms, scale):
    j = frames.approach()
    if j is None:
        return
    t = (frames.stamp_ms[j]-age_ms) / 1000
    xyz = unproject(frames.xy[j], scale)
    xyz[:, 2] += .5*9.81*t*t
    p, v = np.linalg.lstsq(np.column_stack((np.ones(len(j)), t)), xyz, rcond=None)[0]
    if v[2] < 0 and np.isfinite([p, v]).all():
        return p, v


def sample(path, clock, times):
    """Interpolate simulated positions at supported exposure centers only."""
    if not np.isfinite(times).all() or np.any(times < clock[0]) or np.any(times > clock[-1]):
        raise ValueError("Unavailable exposure")
    return np.stack([np.interp(times, clock, a) for a in path.T], axis=1)


def project(blade, run, times, scale):
    cam = lens()
    ball = sample(run.ball_m, run.time_s, times)
    center = sample(blade.center_m, blade.time_s, times)
    return (cam.project(ball)-cam.project(center))*[1., -1.] / radius(scale)


def optical_windows(record, frames):
    """Desk clock sweep. Centered one-substep differences give local rigid speed."""
    lows = []
    m = record.motion
    for j in frames.lows():
        values = []
        for age, offset in product(AGES, (-16, 0, 16)):
            t = (frames.stamp_ms[j]+offset-age)/1000
            win = t + np.array([-1., 1.])/model.HZ
            if win[0] >= 0 and win[1] <= m.time_s[-1]:
                p = model.kinematics(m.at(win))[0]
                speed = (p[1, 2]-p[0, 2])*500*model.HZ
            else:
                speed = None
            values.append(dict(age_ms=age, offset_ms=offset, mm_s=speed))
        speeds = [v["mm_s"] for v in values if v["mm_s"] is not None]
        lows.append(dict(frame_ms=frames.stamp_ms[j], read_ms=frames.read_ms[j],
                         rise_available_ms=frames.read_ms[j+1], xy=frames.xy[j],
                         default=values[4]["mm_s"], speeds=values,
                         span=[min(speeds), max(speeds)] if speeds else None))
    approach = frames.approach()
    return dict(id=record.key, marks=len(frames.xy), missing=np.isnan(frames.xy[:, 0]).sum(),
                enlarged=(frames.size > 1.45).sum(), lows=lows,
                approach_ms=frames.stamp_ms[approach] if approach is not None else None,
                approach_available_ms=frames.read_ms[approach[-1]] if approach is not None else None,
                approach_enlarged=(frames.size[approach] > 1.45).sum() if approach is not None else None)


def compare(frames, state, blade, age, scale, elasticity, detail=False, *,
            spin_rad_s=None, friction=0.):
    """Score only directly observed coordinates. Missing predictions reduce coverage."""
    a, b = frames.lows()
    t = (frames.stamp_ms-age) / 1000
    obs = np.arange(a, b+1)
    obs = obs[np.isfinite(frames.xy[obs]).all(axis=1)]
    out = dict(observed=len(obs), covered=0, hit_ms=[None, None], timing_ms=[None, None],
               timing=[False, False], mae_r=[None, None], offset_r=None, joint=False,
               end="unsupported", end_ms=None)
    if state is None or (state[0]-blade.center_m[0]) @ blade.frames[0].rotation[:, 2] <= .026:
        return out
    run = model.flight(blade, *state, elasticity=elasticity,
                       spin_rad_s=spin_rad_s, friction=friction)
    out.update(end=run.end, end_ms=run.time_s[-1]*1000)
    for i, h in enumerate(run.hits[:2]):
        out["hit_ms"][i] = 1000*h["time"]
        dt = out["timing_ms"][i] = 1000*(h["time"] - t[(a, b)[i]])
        out["timing"][i] = abs(dt) <= 40
    keep = obs[(t[obs] >= 0.) & (t[obs] <= run.time_s[-1])]
    out["covered"] = len(keep)
    if len(keep):
        pred = project(blade, run, t[keep], scale)
        error = pred-frames.xy[keep]
        if keep[-1] == b:
            out["offset_r"] = error[-1]
        out["mae_r"] = np.mean(abs(error), axis=0)
        out["joint"] = (all(out["timing"]) and len(keep) == len(obs)
                        and np.max(out["mae_r"]) <= 1.)
        if detail:
            out["points"] = [dict(frame_ms=frames.stamp_ms[j], read_ms=frames.read_ms[j],
                                  observed=frames.xy[j], simulated=pred[i])
                             for i, j in enumerate(keep)]
    if detail:
        out.update(hits=run.hits[:2], position_m=state[0], velocity_m_s=state[1])
    return out


def grid(record, frames):
    lows = frames.lows()
    approach = frames.approach()
    if len(lows) != 2 or approach is None or approach[-1] >= lows[0]:
        raise ValueError("No distinct approach and two optical windows in this archive")
    incoming_by_camera = {(a, s): incoming(frames, a, s) for a, s in product(AGES, SCALES)}
    for role, tilt, bend in product(MOTIONS, TILTS, [False, True]):
        blade = model.blade_path(record.replay(role), tilt_deg=tilt, flex=bend,
                                 delay_s=.008 if role == "delayed" else 0.)
        for age, scale, law in product(AGES, SCALES, LAWS):
            spec = (age, scale, tilt, bend, law)
            out = compare(frames, incoming_by_camera[age, scale], blade, age, scale, law,
                          detail=spec == DEFAULT)
            yield dict(id=record.key, role=role, spec=spec, **out)


def tally(rows):
    full = [r for r in rows if r["observed"] == r["covered"]]
    timed = [r for r in rows if all(r["timing"])]
    complete = [r for r in full if all(r["timing"])]
    errors = [r["offset_r"] for r in rows if r["offset_r"] is not None]
    delays = [[abs(r["timing_ms"][j]) for r in rows if r["timing_ms"][j] is not None]
              for j in range(2)]
    return dict(n=len(rows), unsupported=sum(r["end"] == "unsupported" for r in rows),
                edge=sum(r["end"] == "edge" for r in rows),
                edge_before_2=sum(r["end"] == "edge" and r["hit_ms"][1] is None for r in rows),
                first=sum(r["timing"][0] for r in rows), second=sum(r["timing"][1] for r in rows),
                crossing_count=[len(x) for x in delays],
                mae_ms=[np.mean(x) if x else None for x in delays],
                observed=sum(r["observed"] for r in rows), covered=sum(r["covered"] for r in rows),
                full=len(full), both=len(timed),
                full_abs_r=np.mean([r["mae_r"] for r in full], axis=0) if full else None,
                full_tip=sum(r["mae_r"][0] <= 1 for r in full),
                full_gap=sum(r["mae_r"][1] <= 1 for r in full),
                timing_and_gap=sum(r["mae_r"][1] <= 1 for r in complete),
                timing_and_tip=sum(r["mae_r"][0] <= 1 for r in complete),
                second_offset_r=np.median(errors, axis=0) if errors else None,
                second_offset_n=len(errors), right_short=sum(e[0] < 0 for e in errors),
                joint=sum(r["joint"] for r in rows))


def ranking(rows):
    return (-sum(r["joint"] for r in rows), -sum(r["covered"] for r in rows),
            sum(sum(r["mae_r"])*r["covered"] for r in rows if r["covered"]))


def choose(past, variants):
    if not past:
        return DEFAULT
    return min(variants, key=lambda s: ranking([group[s] for group in past]))


def learn(rows):
    variants = [(40, 1., tilt, False, law) for tilt, law in product(TILTS, LAWS)]
    past, choices = [], []
    for i in sorted({r["id"] for r in rows}):
        pick = dict(default=DEFAULT, accumulated=choose(past, variants),
                    last=choose(past[-1:], variants), first=choose(past[:1], variants))
        # No trajectory for this id enters the selection above.
        group = {r["spec"]: r for r in rows if r["id"] == i and r["spec"] in variants}
        past.append(group)
        choices.append({k: group[s] for k, s in pick.items()})
    counts = {}
    for name in choices[0]:
        rows = [c[name] for c in choices[1:]]
        delta = np.array([int(c["accumulated"]["joint"]) - int(c[name]["joint"]) for c in choices[1:]])
        counts[name] = dict(tally(rows), gains=(delta > 0).sum(), losses=(delta < 0).sum(),
                            min_margin=delta.sum()-delta.max(),
                            selected=[(r["id"], r["spec"], r["joint"]) for r in rows])
    return counts


def summarize(rows):
    variants = {r["spec"] for r in rows}
    by_spec = {spec: [r for r in rows if r["spec"] == spec] for spec in sorted(variants)}
    best = min(by_spec, key=lambda s: ranking(by_spec[s]))
    groups = {r["id"] for r in rows}
    sensitivity = {}
    for i, key in enumerate(("age_ms", "scale", "tilt_deg", "bend", "restitution")):
        sensitivity[key] = {str(x): tally([r for r in rows if r["spec"][i] == x])
                            for x in sorted({s[i] for s in variants})}
    return dict(default=tally(by_spec[DEFAULT]), nominal=by_spec[DEFAULT], grid=tally(rows),
                best_fixed=best, best=tally(by_spec[best]),
                successful_variants={str(i): sum(r["joint"] for r in rows if r["id"] == i)
                                     for i in sorted(groups)},
                sensitivity=sensitivity)


def evaluate():
    manifest = pins()
    by_id = dict(images())
    arms, optical, rows = [], [], []
    for r in motors():
        arms.append(arm(r))
        if r.key in by_id:
            f = by_id[r.key]
            optical.append(optical_windows(r, f))
            rows.extend(grid(r, f))
    groups = {k: [r for r in rows if r["role"] == k] for k in MOTIONS}
    report = dict(pins=manifest, arms=arms, all_arms=arm_summary(arms), r8=arm_summary(arms[10:]),
                  windows=optical, scores={k: summarize(v) for k, v in groups.items()},
                  lesson=learn(groups["measured"]))
    return report, rows


def dumps(data):
    return json.dumps(data, allow_nan=False, default=lambda a: a.tolist(),
                      separators=(",", ":"), sort_keys=True).encode() + b"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print the full report and all grid rows")
    args = parser.parse_args()
    import gzip
    report, rows = evaluate()
    if args.json:
        sys.stdout.buffer.write(dumps(dict(summary=report, grid=rows)))
    else:
        if ((ROOT / "summary.json").read_bytes() != dumps(report) or
                gzip.decompress((ROOT / "grid.json.gz").read_bytes()) != dumps(rows)):
            raise ValueError("Reproduction differs")
        print(f"Verified {len(rows)} conditional flights and {len(report['arms'])} records")


if __name__ == "__main__":
    main()
