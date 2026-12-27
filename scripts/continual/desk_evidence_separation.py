"""CL1803. Retrospective separability of a fixed measurement by radius discrepancy."""
from __future__ import annotations

import argparse
import gzip
import json
from math import dist

import numpy as np

from . import desk_evidence as study

PLAN = study.ROOT / "SEPARATION.md"
LOCK = "6f414c03a47a521da1745c9f2077658aa5b1b5ddd962696ae81b5a9d01f91180"
REPORT = study.ROOT / "separation.json"
POWERS = study.side_response.POWERS.tolist()


def possible(cases):
    """One nonnegative tolerance must include every true and exclude every false."""
    if not cases or any(not c["accurate"] or c["errors"]["genuine"] is None for c in cases):
        return False
    needed = max(abs(c["errors"]["genuine"]) for c in cases)
    return all(v is None or abs(v) > needed for c in cases for k, v in c["errors"].items()
               if k != "genuine")


def fixed(c):
    """Same test at the unmodified operating point."""
    return bool(c["accurate"] and c["errors"]["genuine"] is not None
                and abs(c["errors"]["genuine"]) <= .75
                and not any(v is not None and abs(v) <= .75 for k, v in c["errors"].items()
                            if k != "genuine"))


def curve(view, history, truth, index):
    """Force a curve for grading. Reuse the original history and size computation."""
    prior = view["prior"]
    radius = prior["key"][-1]
    costs = [1.]*len(POWERS)
    costs[index] = 0.
    forced = dict(prior, count=1, w=costs, marks=view["marks"]["genuine"])
    answer = study.camera_reuse.measure(forced, history, "retrieve")
    area = answer["area"]
    marks = {k: view["marks"][k][index] for k in study.KINDS}
    g = marks["genuine"]
    errors = {k: None if m is None or area is None else
              float((np.sqrt(m["area"])-np.sqrt(area))*radius) for k, m in marks.items()}
    out = dict(accurate=bool(g and dist(g["center"], truth) <= .5*radius), errors=errors)
    return dict(out, possible=possible([out]), fixed=fixed(out))


def along(stream):
    history, slots = [], []
    for item in stream:
        for trial in item["trials"]:
            view = trial["exclude"]
            y = dict(view["prior"], marks=view["marks"]["genuine"])
            power = study.camera_reuse.measure(y, history, "retrieve")["power"]
            curves = [curve(view, history, trial["truth"], j) for j in range(len(POWERS))]
            slots.append(dict(id=item["id"], stamp_ms=trial["stamp_ms"],
                              selected=POWERS.index(power), curves=curves))
        history.append(item["post"]["exclude"])
    return slots


def summary(rows):
    selected = [r["curves"][r["selected"]] for r in rows]
    return dict(n=len(rows), selected_fixed=sum(x["fixed"] for x in selected),
                selected_possible=sum(x["possible"] for x in selected),
                any_possible=sum(any(x["possible"] for x in r["curves"]) for r in rows),
                any_fixed=sum(any(x["fixed"] for x in r["curves"]) for r in rows),
                common=[p for j, p in enumerate(POWERS)
                        if possible([r["curves"][j] for r in rows])])


def check(view, baseline):
    rows = along(view)
    for slot, published in zip(rows, baseline["rows"], strict=True):
        curve_data = slot["curves"][slot["selected"]]
        ok = published["status"] == "correct" and not published["false"]
        if (slot["stamp_ms"] != published["stamp_ms"] or slot["id"] != published["id"]
                or curve_data["fixed"] != ok):
            raise ValueError("Does not reproduce locked primary decision")
    return dict(all=summary(rows), paired=summary([r for r in rows if r["id"] in (51, 52)]), rows=rows)


def report():
    if study.hash_bytes(PLAN.read_bytes()) != LOCK:
        raise ValueError("Unexpected supplemental protocol")
    base = json.loads(study.REPORT.read_bytes())
    if base["film_sha256"] != study.hash_bytes(study.FILM.read_bytes()):
        raise ValueError("Changed measurement archive")
    streams = json.loads(gzip.decompress(study.FILM.read_bytes()))["streams"]
    views = {}
    for mount, scenes in streams.items():
        views[mount] = {}
        for name, stream in scenes.items():
            baseline = base["views"][mount][name]["profiles"]["exclude"]["retrieve"]
            views[mount][name] = check(stream, baseline)
    return dict(views=views, powers=POWERS, plan=LOCK, primary=study.hash_bytes(study.REPORT.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = report()
    study.check_or_record(REPORT, data, args.record)
    for mount, scenes in data["views"].items():
        for name, v in scenes.items():
            print(mount, name, v["all"], v["paired"])
