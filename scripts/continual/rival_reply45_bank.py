"""CL2045. Distinct low-risk direct actions from earlier local movement practice."""
from pathlib import Path
from time import process_time

import numpy as np

from .rival_reply45_screen import META, ROOT, PLAN, PRACTICE, checked, motion, pins, save

BANK = ROOT/"bank.json"
RULES = ROOT/"PRACTICE.md"


def examine(d):
    paid = d["legal"].astype(bool)
    shape = paid.shape
    assert shape[:2] == d["jerk"].shape and shape[2] == 3
    nominal = paid[:, :, 0]
    base = nominal[:, :1]
    stable = paid.all(2)
    won = nominal.sum(0)
    displaced = (base & ~nominal).sum(0)
    slip = (paid[:, :1] & ~paid).sum((0, 2))
    survival = stable.sum(0)
    cost = np.sqrt(d["jerk"].mean(0)/d["jerk"][:, 0].mean())
    ally = nominal & base
    x, l = d["launch"], d["landing"]
    mirror = np.sign(d["f"][:, 0:1])
    y = np.stack([x[:, :, 3], x[:, :, 4], l[:, :, 1], l[:, :, 0]*mirror], axis=-1)
    dy = np.where(ally[:, :, None], y-y[:, :1], 0.)
    assert np.isfinite(dy).all()
    scale = np.array([.35, .35, .16, .16])
    effect = dy.sum(0)/np.maximum(1, ally.sum(0))[:, None]
    magnitude = np.linalg.norm(dy/scale, axis=-1)
    amount = np.median(magnitude[base[:, 0]], axis=0)
    return dict(won=won, displaced=displaced, slip=slip, stable=survival, jerk=cost,
                mean=effect, amount=amount, scaled=effect/scale)


def choose(d):
    z = d["z"]
    r = examine(d)
    valid = ((r["displaced"] == 0) & (r["slip"] <= 2) & (r["stable"] >= r["stable"][0]-1)
             & (r["jerk"] <= 1.05) & (r["amount"] >= .10))
    keys = np.flatnonzero(valid)
    if len(keys) < 3:
        raise ValueError("Insufficient physically distinct safe movement options")
    # Prefer current awards, all-height stability and retained paid perturbations.
    # The remaining directions represent different combinations of pressure,
    # lift, length and cross-court angle. No successor labels enter this screen.
    immediate = (6*r["won"]+2*r["stable"]-r["slip"]).astype(float)
    first = int(keys[np.lexsort((keys, -r["amount"][keys], -immediate[keys]))[0]])
    selected = [0, first]
    while len(selected) < 5:
        remaining = np.setdiff1d(keys, selected)
        if not len(remaining):
            break
        gap = r["scaled"][remaining, None]-r["scaled"][selected]
        distance = np.linalg.norm(gap, axis=2).min(1)
        merit = distance*np.sqrt(r["amount"][remaining])/(1.+.12*r["slip"][remaining])
        index = int(remaining[np.argmax(merit)])
        selected.append(index)
    def card(i):
        fields = {k: a[i].tolist() for k, a in r.items() if k != "scaled"}
        return dict(id=i, direction=z[i].tolist(), **fields)
    return dict(pool=len(z), eligible=len(keys), immediate=str(first),
                actions={str(i) if i else "stock": card(i) for i in selected})


def learn():
    files = {Path(__file__), Path(motion.__file__), PLAN, RULES}
    checked(META, files)
    with np.load(PRACTICE) as data:
        result = choose(data)
    save(BANK, dict(**result, cpu=process_time(), pins=pins(files)))
    print(result["eligible"], {k: r["mean"] for k, r in result["actions"].items()})


if __name__ == "__main__":
    learn()
