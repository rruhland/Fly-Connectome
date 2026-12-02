"""Estimate at the second weak search whether the ordinary receiver still recovers."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt321_early_opportunities as timing
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt322_early_risk")
TRAIN = tuple(Path("artifacts")/name for name in (
    "tt278_fresh_cell_transfer/after.json.gz", "tt287_ordinary_cell_learning/after.json.gz",
    "tt291_full_memory_course/origin.json.gz", "tt294_earned_retention/held-fifo.json.gz",
    "tt297_frozen_reproduction/fifo.json.gz", "tt287_ordinary_cell_learning/live.json.gz",
    "tt291_full_memory_course/live.json.gz"))
HISTORICAL_RECALL = 0.85
RIDGE = 12.0


def features(a,b=None):
    def note(q):
        sep = q.get("best_separation_m")
        return [bool(q["bounced"]), np.log1p(q["contact_trials"]), np.log1p(q["legal_trials"]),
                sep is None, min(.30, float(sep)) if sep is not None else .30, bool(q.get("chosen"))]
    if b is None:
        return np.r_[a["p"], note(a)]
    p, q = np.array(a["p"]), np.array(b["p"])
    return np.r_[p, q, (q-p)*60/(b["tick"]-a["tick"]), note(a), note(b)]


def records(paths, clock, excluded=()):
    used = set(excluded)
    rows = []
    for path in paths:
        for r in _read(path)["rows"]:
            release = r["shot"]["id"]
            if release in used:
                continue
            used.add(release)
            for i,o in enumerate(r["placements"]["delivered"]):
                contact = o["near_contact"]
                stop = contact["time"] if contact else r["events"][-1]["time"]
                offers = r["placements"]["delivered"]
                if not contact and i+1<len(offers):
                    stop = min(stop,offers[i+1]["far_contact"]["time"])
                notes = [q for q in r["searches"] if o["far_contact"]["time"]<=q["tick"]/60<stop]
                index = timing.opportunities(notes)[clock]
                if index is None:
                    continue
                rows.append(dict(release=release, leg=o["leg"], x=features(*notes[:index+1]), miss=int(not o["near_landed"]),
                                 kind="paid" if o["near_landed"] else "touched_fault" if contact else "untouched",
                                 s_to_contact=(stop-notes[index]["tick"]/60) if contact else None))
    return rows


def fit(rows):
    x = np.stack([r["x"] for r in rows])
    y = np.array([r["miss"] for r in rows])
    # Each training game gets equal aggregate weight, including short failed games.
    counts = Counter(r["release"] for r in rows)
    w = np.array([1/counts[r["release"]] for r in rows])
    w *= len(rows)/w.sum()
    mean = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x-mean)**2, axis=0, weights=w))
    scale[scale<1e-8] = 1
    design = (x-mean)/scale
    intercept = np.average(y,weights=w)
    coef = np.linalg.solve((design.T*w)@design + RIDGE*np.eye(x.shape[1]), (design.T*w)@(y-intercept))
    return mean,scale,coef,intercept


def predict(model,row):
    center,scale,coef,base = model
    return float((row["x"]-center)/scale@coef+base)


def summary(rows,score,cut):
    selected = [r for r,v in zip(rows,score,strict=True) if v>=cut]
    return dict(eligible=dict(Counter(r["kind"] for r in rows)),
                selected=dict(Counter(r["kind"] for r in selected)),
                distinct_starts=len({r["release"] for r in selected}),
                rows=[dict(id=r["release"],leg=r["leg"],kind=r["kind"],risk=v,selected=v>=cut,
                           s_to_contact=r["s_to_contact"]) for r,v in zip(rows,score,strict=True)])


def estimate(clock):
    held_ids = {r["shot"]["id"] for f in timing.SOURCES for r in _read(f)["rows"]}
    train = records(TRAIN,clock,held_ids)
    test = records(timing.SOURCES,clock)
    ids = {r["release"] for r in train}
    models = {i:fit([r for r in train if r["release"]!=i]) for i in ids}
    oof = [predict(models[r["release"]],r) for r in train]
    # A single cut chosen only on historical out-of-release miss scores.
    cut = float(np.quantile([v for r,v in zip(train,oof,strict=True) if r["miss"]],
                            1-HISTORICAL_RECALL,method="lower"))
    model = fit(train)
    return dict(inputs={str(p):_hash(p) for p in (*TRAIN,*timing.SOURCES)},
           training_ids=sorted(ids),assessment_ids=sorted(held_ids),penalty=RIDGE,
           recall_target=HISTORICAL_RECALL,cut=cut,
           model=[v.tolist() for v in model],crossfit=summary(train,oof,cut),
           held=summary(test,[predict(model,r) for r in test],cut))


def run():
    ROOT.mkdir(parents=True,exist_ok=True)
    result = {k:estimate(k) for k in ("first_two_searches_weak", "first_search_weak")}
    _write(ROOT/"results.json",result)


if __name__ == "__main__":
    run()
