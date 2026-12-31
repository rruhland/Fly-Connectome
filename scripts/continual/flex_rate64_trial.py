"""CL2064. Fully responsive simulated transfer with shared vs own earlier histories."""
import argparse
import json
from copy import deepcopy
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import flex_rate64_fit as fit
from .flex_rate64_bank import old, motor, live, dev, delivery, ROOT, PLAN, ZERO, SEEDS

PANELS = {"exact": 0., "intermediate": .25}
BASE, ROOMS = SEEDS["test"]
OWN = ("carrier", "auto", "general", "frozen")
SHARED = ("warm", "pooled", "uniform", "first", "wrong")
ROLES = OWN+SHARED
BATCH = 4


def paths():
    src = fit.sim
    c = src.c
    modules = (src, src.practice, src.fast, src.optical, src.evidence, src.fast.d, src.steering,
               src.earlier, fit, fit.search, fit.bank, motor, motor.base, motor.optical, old, old.screen,
               old.screen.bank, dev, dev.cameras, dev.cameras.optics, dev.score, delivery.sim,
               delivery.sim.replay, c)
    return delivery.sources() | {Path(__file__), PLAN, fit.FIT, *[Path(x.__file__) for x in modules],
        ROOT/"practice.npz", ROOT/"conditional.npz", ROOT/"general.npz",
        old.screen.ROOT/"conditional.npz", old.screen.ROOT/"unconditional.npz", dev.STATIC,
        src.evidence.ROOT/"cues.npy", delivery.sim.replay.SOURCE, c.CPP, src.fast.d.OLD,
        src.fast.d.CURVES, c.CPP.with_name("sliding_impact.inc"), c.CPP.with_name("fast_impact.cpp")}


def readout(role, specialist, general, evidence):
    if role not in ROLES:
        raise ValueError("unknown role")
    w = evidence.weights()
    if role in ("carrier", "frozen") or evidence.samples == 0:
        return ZERO, w
    if role in ("general", "pooled"):
        return general, w
    if role == "uniform":
        w = np.full(4, .25)
    if role == "wrong":
        w = np.roll(w, 2)
    return motor.combine(specialist, w), w


def room(i, panel, prior, specialist, general):
    p, law, tool, partner = fit.bank.room("test", i, PANELS[panel])
    actors = {role: live.prior.player("curve") for role in OWN}
    evidence = {role: motor.optical.Evidence() for role in (*OWN, "first")}
    runs = []
    histories = {role: [] for role in ROLES}
    for j, drop in enumerate(p):
        cache = {}
        # Freeze every input before revealing any result from this offer.
        for role in ROLES:
            owner = role if role in OWN else "carrier"
            state = actors[owner]
            optical = evidence["first" if role == "first" else owner]
            theta, w = readout(role, specialist, general, optical)
            token = state.weights().tobytes(), state.estimate().values().tobytes(), theta.tobytes()
            if token not in cache:
                row, cost = fit.bank.episode(drop, law, i, j, state, prior, theta)
                row.update(i=i, j=j, cost=cost.tolist() if cost is not None else None)
                cache[token] = len(runs)
                runs.append(row)
            histories[role].append(dict(index=cache[token], prior=optical.samples,
                                        owner=owner, weights=w.tolist(), correction=theta.tolist(),
                                        before=deepcopy(state.save())))
        assert len({runs[ix]["start"] for ix in cache.values()}) == 1
        if j == 0:
            assert len(cache) == 1
        for owner in OWN:
            if owner == "frozen":
                continue
            row = runs[histories[owner][-1]["index"]]
            actors[owner] = live.prior.advance(actors[owner], {"reading": row["reading"]})
            evidence[owner].add(row["cost"])
            if owner == "carrier" and evidence["first"].samples == 0:
                evidence["first"].add(row["cost"])
        for role in ROLES:
            current = histories[role][-1]
            current["after"] = deepcopy(actors[current["owner"]].save())
    return dict(i=i, panel=panel, tool=tool, partner=partner, histories=histories, runs=runs)


def blocks(panel):
    return [ROOT/f"{panel}-{start:02d}.json.gz" for start in range(0, ROOMS, BATCH)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--panel", choices=PANELS)
    args = parser.parse_args()
    t = process_time()
    dev.locked()
    pins = delivery.pins(paths())
    prior = old.screen.models()["unconditional"]
    specialist, general = fit.models()
    with patch.object(dev, "STUDY", BASE):
        for panel in PANELS:
            if args.panel and args.panel != panel:
                continue
            for index, path in enumerate(blocks(panel)):
                if path.exists() and args.record:
                    assert delivery.read(path)["pins"] == pins
                    continue
                start = BATCH*index
                result = [room(i, panel, prior, specialist, general) for i in range(start, start+BATCH)]
                data = dict(pins=pins, rooms=result)
                if args.record:
                    delivery.store(path, data)
                assert delivery.read(path) == json.loads(json.dumps(data, allow_nan=False))
                print(panel, start+BATCH, sum(len(r["runs"]) for r in result),
                      round(process_time()-t, 2), flush=True)


if __name__ == "__main__":
    main()
