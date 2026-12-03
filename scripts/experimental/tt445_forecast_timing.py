"""Measure how footprint forecast accuracy trades off against remaining actuator time."""
import numpy as np

from . import tt445_optical_footprint as study

DEPTHS = (-.66, -.92, -1.14, -1.30, -1.40)


def observed_depths(release, frames, offers):
    samples = []
    for index, offer in enumerate(offers):
        far_tick = offer["far_contact"]["time"] * 60
        end = (offers[index+1]["far_contact"]["time"] * 60
               if index+1 < len(offers) else frames[-1][0]+1)
        cue = next((r for r in frames if far_tick < r[0] < min(end, far_tick+72)
                    and study.game.old.can_latch(r[1])), None)
        if cue is None:
            continue
        offset = study.footprint(frames, cue[0], end)
        if offset is None:
            continue
        window = [r for r in frames if cue[0] <= r[0] < min(end, cue[0]+33)
                  and r[1] is not None and r[1][4] < -.8]
        for depth in DEPTHS:
            first = next((r for r in window if r[1][1] < depth), None)
            if first is None:
                continue
            tick, x, q, ref, *_ = first
            prev = next((r[2] for r in frames if r[0] == tick-1), q)
            contact = offer["near_contact"]
            samples.append(dict(release=release, depth=depth, leg=offer["leg"], paid=offer["near_landed"],
                                key=study.cue_key(x,q,ref,prev).tolist(), offset=offset.tolist(),
                                clocks=None if contact is None else contact["time"]*60-tick))
    return samples


def report():
    _, pairs = study.corpus()
    samples = []
    for source in study.SOURCES:
        for row in study._read(source)["rows"]:
            samples.extend(observed_depths(row["id"],row["public"],row["placements"]["delivered"]))
    for case in study._read(study.RECEIVES/"practice.json.gz")["rows"]:
        row = case["baseline"]
        samples.extend(observed_depths(row["id"],row["controls"],row["placements"]["delivered"]))
    results = []
    for depth in DEPTHS:
        rows = [r for r in samples if r["depth"] == depth]
        errors = []
        constant = []
        for release in sorted({r["release"] for r in rows}):
            learner = study.FootprintModel([r for r in rows if r["release"] != release], pairs)
            for r in rows:
                if r["release"] == release:
                    estimate, _ = learner.nominal(r["key"])
                    errors.append(np.linalg.norm(estimate-r["offset"]))
                    constant.append(np.linalg.norm(learner.y.mean(0)-r["offset"]))
        time_left = [r["clocks"] for r in rows if r["clocks"] is not None]
        results.append(dict(depth=depth, receipts=len(rows), leave_release_out_rms_m=float(np.sqrt(np.mean(np.square(errors)))),
                            constant_rms_m=float(np.sqrt(np.mean(np.square(constant)))),
                            clocks_to_contact_p10_median_p90=np.quantile(time_left,[.1,.5,.9]).tolist()))
    study._write(study.ROOT/"forecast-timing.json", results)


if __name__ == "__main__":
    report()
