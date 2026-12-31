"""CL1996. RGB identity, per-exposure delivery cost and public prediction drift."""
import json
import sys
import numpy as np

from . import rival_crop_native as job, rival_rgb_score as previous

DEADLINE = 2/60.


def percentiles(values):
    p = np.percentile(values, [50, 95, 100])
    return dict(zip(("median", "p95", "max"), map(float, p)))


def timing(frames, field):
    rows = [frame[field] for frame in frames]
    result = {k+"_ms": percentiles([1000.*r[k] for r in rows]) for k in
              ("render_cpu", "render_wall", "detection_cpu", "detection_wall", "cpu", "wall")}
    result.update(n=len(rows), valid=sum(r["observation"] is not None for r in rows),
                  on_time=sum(r["wall"] <= DEADLINE for r in rows),
                  delivered=sum(r["wall"] <= DEADLINE and r["observation"] is not None for r in rows))
    return result


def optics(frames):
    diffs = [np.subtract(f["crop"]["observation"], f["full"]["observation"])
             for f in frames if all(f[x]["observation"] is not None for x in ("crop", "full"))]
    stats = dict(paired=len(diffs), changed_frames=sum(f["pixels"] > 0 for f in frames),
                 changed_pixels=sum(f["pixels"] for f in frames), pixels=len(frames)*job.crop.SIZE**2,
                 peak_channel_error=max(f["worst"] for f in frames),
                 exact_observations=sum(f["crop"]["observation"] == f["full"]["observation"] for f in frames))
    if diffs:
        delta = np.abs(diffs)
        stats["center_px"] = percentiles(np.linalg.norm(delta[:, :2], axis=1))
        for i, key in enumerate(("slope", "width", "thickness", "fit", "area"), start=2):
            stats[key] = percentiles(delta[:, i])
    return stats


def predict(model, record, frames, field, *, deadline=False):
    """Use a fixed two-read delay. Apply actual service cost only in the sensitivity check."""
    blade = [None]*5
    for f in frames:
        j = f["tick"]-record["start"]
        if not 0 <= j <= 2:
            raise ValueError("Unexpected capture clock")
        r = f[field]
        if not deadline or r["wall"] <= DEADLINE:
            blade[j] = r["observation"]
    x = previous.approach.basis(record["ball"][:5], blade, latency=2)
    return None if x is None else previous.approach.predict(model, x).tolist()


def predictions(run):
    practice = previous.read(909)
    data = practice if run["panel"] == 909 else previous.read(914)
    groups, _, x, y = previous.records(practice, previous.VIEW, "rgb")
    results = []
    for i, game in enumerate(run["games"]):
        ref = data["games"][i]
        if job.fingerprint(game["proof"]) != job.fingerprint(ref["audit"]):
            raise ValueError("Different native events")
        mask = groups != i if data is practice else np.ones(len(groups), dtype=bool)
        model = previous.approach.fit(x[mask], y[mask])
        used = 0
        for r in ref["rows"]:
            start = r["start"]
            frames = [f for f in game["frames"] if f["start"] == start]
            ticks = [t for t in range(start, start+3) if not t%2]
            if [f["tick"] for f in frames] != ticks:
                raise ValueError("Missing or duplicate frame")
            for f in frames:
                if f["full"]["observation"] != r["blade"][f["tick"]-start]:
                    raise ValueError("Changed reference measurement")
            used += len(frames)
            result = dict(i=i, start=start, label=r["label"], low=bool(previous.policy.low(r["label"])))
            for field in ("full", "crop"):
                result[field] = predict(model, r, frames, field)
                result[field+"_deadline"] = predict(model, r, frames, field, deadline=True)
            results.append(result)
        if (run["panel"], i) == (914, 7):
            extra = [f["tick"] for f in game["frames"] if f["start"] == 1562]
            if extra != [1562, 1564]:
                raise ValueError("Missing terminal exposure")
            used += len(extra)
        if used != len(game["frames"]):
            raise ValueError("Unexpected additional exposure")
    return results


def right(r, name):
    return r[name] is not None and (r[name][0] > 0) == (r["label"][0] > 0)


def comparison(pred, field):
    eligible = [r for r in pred if r[field] is not None]
    paired = [r for r in eligible if r["full"] is not None]
    return dict(n=len(pred), available=len(eligible), missing=len(pred)-len(eligible),
                correct=sum(right(r, field) for r in pred), low=sum(r["low"] for r in pred),
                low_correct=sum(r["low"] and right(r, field) for r in pred),
                gained=sum(not right(r, "full") and right(r, field) for r in pred),
                displaced=sum(right(r, "full") and not right(r, field) for r in pred),
                mae=np.mean([abs(np.subtract(r[field], r["label"])) for r in eligible],
                            axis=0).tolist() if eligible else None,
                drift=percentiles([abs(r[field][0]-r["full"][0]) for r in paired]) if paired else None)


def summarize(run):
    frames = [f for g in run["games"] for f in g["frames"]]
    n = 4 if run["label"] == "pilot" else 24
    if len(frames) != run["count"] or len(run["games"]) != n or run["plan"] != job.PLAN:
        raise ValueError("Incomplete run")
    if any(f["first"] != ("crop" if i%2 else "full") for i, f in enumerate(frames)):
        raise ValueError("Wrong exposure order")
    pred = predictions(run)
    result = {field: timing(frames, field) for field in ("full", "crop")}
    result["optics"] = optics(frames)
    result["predictions"] = {k: comparison(pred, k) for k in
                             ("full", "crop", "full_deadline", "crop_deadline")}
    ratio = result["full"]["wall_ms"]["p95"]/result["crop"]["wall_ms"]["p95"]
    center = result["optics"].get("center_px", {})
    gate = dict(speed=ratio >= 3., delivery=result["crop"]["delivered"] >= .95*len(frames),
                center="max" in center and center["max"] <= 1.,
                retained=result["predictions"]["crop"]["displaced"] == 0)
    result.update(gate=gate, passes=all(gate.values()), p95_wall_ratio=ratio, rows=pred,
                  total_cpu=run["total_cpu"], observed_cotenancy_cpu=run["observed_cotenancy_cpu"])
    return result


if __name__ == "__main__":
    label = sys.argv[1]
    if label not in [f"{phase}-{sample}" for phase in ("pilot", "practice", "transfer")
                     for sample in ("msaa", "single")]:
        raise ValueError(label)
    report = summarize(json.loads((job.ROOT/f"{label}.json").read_bytes()))
    with (job.ROOT/f"{label}-score.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print({k: v for k, v in report.items() if k != "rows"})
