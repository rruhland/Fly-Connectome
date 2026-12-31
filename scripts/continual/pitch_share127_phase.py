"""Does the simplified projection on the historical dynamics show the same difficulty?"""
from pathlib import Path
import json
import gzip
from time import process_time

import numpy as np

from . import pitch_share127_panel as panel
from .pitch_share127_panel import screen, ROOT, fit, learned

ROLES = ("frozen", "prior", "carry")
OUT = ROOT/"phase.npz"


def timing(values):
    a = np.array(values)
    return dict(n=len(a), active=int((a >= 0).sum()), ms=np.quantile(1000.*a[a >= 0], [.1, .5, .9]).tolist())


def main():
    start = process_time()
    sources = {Path(__file__), panel.PLAN, ROOT/"DIAGNOSTIC.md", screen.TAPE}
    roster, physical = [], []
    for index in range(8):
        path = panel.path("desk", index)
        sources.add(path)
        doc = json.load(gzip.open(path))
        assert doc["pins"] == panel.pins()
        roster.extend((row["paths"][0].get("start") or -1.) for row in doc["trials"])
        physical.append(panel.room("desk", index)[0])
    def active(y):
        t = y[..., 13]
        return timing(np.where(t < 50, t/30., -1.).ravel())
    with np.load(screen.TAPE, allow_pickle=False) as data:
        regular = active(data["rows"][0])
    trials = {}
    for key, shift in (("early", .040), ("usual", 0.), ("late", -.040)):
        runs = []
        for i in range(8):
            d = screen.train.batch(2128100+i, 8, 8, True)
            threshold = d.lens[..., 5]-d.p[..., 117, None]+shift
            d.p[:] = physical
            d.lens[..., 5] = threshold+d.p[..., 117, None]
            d.config[:, 0] = 1.
            d.config[:, 1] = .007602
            d.config[:, 2] = -1.
            d.config[:, 3:] = fit.rig.body.bodies()["coupled"]
            controls = fit.run(d, [learned()[k] for k in ROLES[:2]], "frozen")
            carry = fit.run(d, learned()["carry"])
            runs.append([*controls, carry[0]])
        trials[key] = np.concatenate(runs, axis=1)
    with OUT.open("xb") as f:
        np.savez_compressed(f, **trials)
    results = {k: dict(timing=active(v[0]), tests=screen.describe(v, ROLES)) for k, v in trials.items()}
    for k, row in results.items():
        print(k, row["timing"], [x["all"]["reached"] for x in row["tests"].values()])
    fit.src.write(ROOT/"phase.json", dict(results=results, desk=timing(roster), screen=regular,
                    files=fit.src.pin(sources | {OUT}), cpu=process_time()-start))


if __name__ == "__main__":
    main()
