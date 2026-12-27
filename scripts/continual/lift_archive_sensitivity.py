"""CL1759 exploratory mechanical stress. No changes to policies or selection.

Replay each issued movement at every combination of CL1739 placement, CL1698
spin and CL1756 time shifts, including the original settings on every axis.
How much of the apparent hindsight opportunity survives the perturbations?
"""
from itertools import product
from pathlib import Path

import numpy as np

from . import lift_archive_screen as screen
from .lift_archive_screen import fit

OUT = fit.ROOT/"sensitivity.json.gz"
WORLDS = tuple(product((0, -8, 8), (None, -8, 8)))


def eligibility(rows, size):
    """No more rapid turns in either stream. Separately protect the stop."""
    quiet = np.zeros((len(rows), size), bool)
    held = np.zeros_like(quiet)
    for i, r in enumerate(rows):
        if not r["active"]:
            continue
        motions = r["motion"][:size]
        for j, m in enumerate(motions):
            quiet[i, j] = all(m[field]["rapid"] <= motions[0][field]["rapid"]
                              for field in ("issued", "measured"))
            held[i, j] = quiet[i, j] and r["stopped"] and m["hold_deg"] <= motions[0]["hold_deg"]
    return quiet, held


def opportunities(grades, eligible):
    """Per-offer upper bound with no loss on any paired exposure or height."""
    # Shape is offer, placement/spin, threshold, timing, policy.
    preserve = (grades >= grades[..., :1]).all(axis=(1, 2, 3))
    nominal = grades[:, 0, :, 6]
    low = grades.min(axis=(1, 3))
    nominal_gain = (nominal > nominal[..., :1]).all(axis=1)
    floor_gain = (low > low[..., :1]).all(axis=1)
    strict = eligible & preserve & nominal_gain & floor_gain
    all_better = eligible & (grades > grades[..., :1]).all(axis=(1, 2, 3))
    return dict(n=int(strict.any(axis=1).sum()), pairs=int(strict.sum()),
                all_better=int(all_better.any(axis=1).sum()),
                choices=[np.flatnonzero(mask) for mask in strict],
                nominal_gain=((nominal-nominal[..., :1])*strict[:, None]).max(axis=2).sum(axis=0),
                floor_gain=((low-low[..., :1])*strict[:, None]).max(axis=2).sum(axis=0))


def stress(study, sim, sample, r):
    e, p, _, _, old = sample
    assert old["seed"] == r["seed"]
    u = np.repeat(e["tape"][None], len(r["pitch"]), axis=0)
    u[:, :, 1:4] = r["pitch"]
    outputs = []
    for y_mm, spin in WORLDS:
        a = p.copy()
        a[116] += y_mm/1000.
        if spin is not None:
            a[138] = spin
        outputs.append(fit.grades(study.base, sim, a, e, u, range(-6, 7)))
    np.testing.assert_array_equal(outputs[0], r["phases"])
    return np.stack(outputs)


def main():
    from . import strike_lookup as study
    base = study.base
    cpu = base.run.audit.archive.cpu_time
    doc = screen.read(screen.RESULTS)
    rows = doc["rows"]
    assert base.src.pins(list(map(Path, doc["pins"]))) == doc["pins"]
    files = [Path(__file__), Path(screen.__file__), screen.RESULTS, fit.FIT]
    size = 1+len(screen.read(fit.FIT)["archive"])
    batch = []
    with base.fit.runtime() as (_, sim):
        for sample, r in zip(fit.records(study, files, False), rows, strict=True):
            batch.append(stress(study, sim, sample, r))
            if len(batch) % 24 == 0:
                print(len(batch), cpu(), flush=True)
    output = np.stack(batch)
    common = np.stack([a[..., r["indices"]] for a, r in zip(output, rows, strict=True)])
    split = {"time": [0], "place": [0, 3, 6], "spin": [0, 1, 2], "all": list(range(9))}
    flags = dict(zip(("quiet", "held"), eligibility(rows, size), strict=True))
    stats = {}
    for name, indices in split.items():
        low = common[:, indices].min(axis=(1, 3))
        stats[name] = dict(floor=low.sum(axis=0),
                           **{k: opportunities(output[:, indices, :, :, :size], v)
                              for k, v in flags.items()})
    fit.write(OUT, dict(worlds=WORLDS, roles=screen.ROLES, results=output,
                        seeds=[r["seed"] for r in rows], stats=stats,
                        pins=base.src.pins(files), cpu=cpu()))
    print("Measured CPU", cpu())


if __name__ == "__main__":
    main()
