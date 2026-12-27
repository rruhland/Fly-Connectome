"""CL1739. Post hoc check of the speed proxy under lateral release shifts."""
import gzip
import json
from pathlib import Path
import resource

import numpy as np

from . import repeat_cause as grade
from .patch_speed import ROOT

ROLES = ("prior", "point", "disk", "erase")
SCORE = ROOT / "results.json.gz"
LEVEL = ROOT.parent / "cl1730_readiness_margin/results.json.gz"
FILM = ROOT.parent / "cl1699_paired_spin_drive/recent.json.gz"
ARMS = ROOT.parent / "cl1710_delay_readout/results.json.gz"


def contrast(rows, i):
    actual, timing, proxy = [np.array([r[key][i] for r in rows])
                             for key in ("all", "timing", "proxy")]
    return dict(total=int(actual.sum()), timing=int(timing.sum()), proxy=int(proxy.sum()),
                lost=int(np.maximum(timing-actual, 0).sum()),
                over=int(np.maximum(proxy-actual, 0).sum()),
                under=int(np.maximum(actual-proxy, 0).sum()))


def issue(sim, shift, r, film, response):
    assert r["seed"] == film["seed"]
    p = np.array(film["params"])
    if response is not None:
        p[31:58] = response
    u = np.repeat(np.array(film["tape"])[None], len(ROLES), axis=0)
    u[:, :, 1:4] = [r["actors"][key]["pitch"] for key in ROLES]
    end = (film["stop"]+p[107])/30
    outcomes = []
    for mm in (0, -8, 8):
        q = p.copy()
        q[116] += mm/1000.
        h = np.stack([sim(shift(q, k), u) for k in range(-6, 7)])
        outcomes.append(np.stack([grade.counts(h, end, cut) for cut in (45, 50)]))
    grades = np.stack(outcomes)
    np.testing.assert_array_equal(grades[0].transpose(2, 0, 1),
                                  [r["actors"][k]["phases"][:2] for k in ROLES])
    return dict(seed=r["seed"], arm=r["arm"], group=r["group"],
                timing=grades[0, 0].min(0).tolist(), proxy=[r["actors"][k]["disk_floor"] for k in ROLES],
                all=grades[:, 0].min(axis=(0, 1)).tolist(), high=grades[:, 1].min(axis=(0, 1)).tolist(),
                by_offset=grades.min(axis=2).tolist())


def main():
    from . import drop_timing as timing, sliding_impact as fork
    files = [SCORE, FILM, LEVEL, ARMS, Path(__file__), ROOT/"POSITION.md",
             Path(timing.__file__), Path(grade.__file__), Path(fork.__file__), fork.sim.CPP, fork.CONTACT]
    archive = grade.read(SCORE)
    assert grade.pins(map(Path, archive["pins"])) == archive["pins"]
    current = {r["seed"]: r for r in grade.read(LEVEL)["rows"]}
    old = {r["seed"]: r for r in grade.read(FILM)["rows"]}
    arm = grade.read(ARMS)["data"]
    out, summary = {}, {}
    with fork.runtime() as sim:
        for panel, batch in archive["data"].items():
            out[panel] = rows = []
            for i, r in enumerate(batch):
                seed = r["seed"]
                if panel in arm:
                    ref = arm[panel][i]
                    assert ref["seed"] == seed
                    film, response = old[seed], ref["response"]
                else:
                    film, response = current[seed][panel]["film"], None
                rows.append(issue(sim, timing.desynchronize, r, film, response))
            summary[panel] = {k: contrast(rows, i) for i, k in enumerate(ROLES)}
            print(panel, summary[panel], flush=True)
    cpu = sum(r.ru_utime+r.ru_stime for r in map(
        resource.getrusage, (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)))
    result = dict(rows=out, summary=summary, pins=grade.pins(files), cpu=cpu, roles=ROLES)
    with (ROOT/"position.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    print(cpu)


if __name__ == "__main__":
    main()
