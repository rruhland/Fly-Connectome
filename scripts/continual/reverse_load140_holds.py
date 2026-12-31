"""Fork the CL2132 field at every active receipt of the bounded simulation."""
import gzip
import json
from time import process_time

import numpy as np

from . import clock_power132_risk as witness
from .reverse_load140_limited import bounded, BOUNDS, panel, plan, run


def summarize(original, limited):
    if len(original) != len(limited):
        raise ValueError("unpaired interruption histories")
    worst = np.array([[v[:, 4].max() for v in group] for group in (original, limited)])
    diff = worst[1] - worst[0]
    return dict(original=witness.report(original), limited=witness.report(limited),
                delta_mm=diff.tolist(), worse=int((diff > 1.e-9).sum()),
                better=int((diff < -1.e-9).sum()), median_difference=float(np.median(diff)))


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    start = process_time()
    models, orig, params, _ = panel.materials()
    records, summary = {}, {}
    with gzip.open(witness.TABLE) as src:
        baseline = json.load(src)
    assert tuple(baseline["labels"]) == witness.HEADER
    for height in plan.HEIGHTS:
        pairs = {n: ([], []) for n in plan.CARRY}
        for i in range(8):
            with gzip.open(plan.ROOT/f"bounded-{height}-{i}.json.gz") as src:
                previous = {(r["rate"], r["j"]): r for r in json.load(src) if r["mode"] == "carry"}
            x, camera, cfg = panel.room(height, i)
            for rate, tag in plan.CARRY.items():
                player = panel.source.Skill("carry", models, orig)
                player.profile = (rate, rate//2)
                for j, point in enumerate(x):
                    with bounded(BOUNDS):
                        row, lesson = panel.one(point, camera(j), j, cfg[j], player, params)
                    saved = previous[rate, j]
                    assert row["dense_hash"] == saved["dense_hash"] and row["scores"] == saved["scores"]
                    assert lesson["after"] == saved["after"]
                    earlier = np.array(baseline["cases"][height][f"{i}-{j}-{tag}"])
                    limited = witness.receipts(point, cfg[j], row)
                    assert bool(len(limited)) == bool(len(earlier))
                    records[f"{height}-{i}-{j}-{rate}"] = limited.tolist()
                    if len(limited):
                        pairs[rate][0].append(earlier)
                        pairs[rate][1].append(limited)
            print(height, i, round(process_time()-start, 2), flush=True)
        for rate, values in pairs.items():
            summary[f"{height}_{rate}"] = summarize(*values)
    path = plan.ROOT/"interrupts.json.gz"
    payload = run.encode(dict(labels=witness.HEADER, cases=records))
    if path.exists():
        assert gzip.decompress(path.read_bytes()) == payload
    else:
        with path.open("xb") as f:
            f.write(gzip.compress(payload, compresslevel=6, mtime=0))
    plan.save(plan.ROOT/"interrupts.json", dict(data=summary, cpu=process_time()-start))


if __name__ == "__main__":
    main()
