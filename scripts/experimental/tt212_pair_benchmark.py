"""Measure TT212 on frozen TT204 shared and TT205 genuinely divergent whole points."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from . import tt204_confirmed_reuse_outcomes as shared
from . import tt205_reuse_cause as changed
from . import tt212_shared_prefix as pair
from .tt4_transfer_trial import _hash, _read, _write
from .tt54_training_speedups import enabled
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt212_shared_prefix")
mpc, course, season = pair.mpc, changed.course, changed.season
CAP = 240
CASES = ("divergent", "identical")


def build(case, raw):
    def priors(file, engine):
        return changed.physical.Carried(file, engine, practice=[course.PRACTICE], held=held)

    def actor(kind, examples):
        rank = season.fresh.shot.Coverage(_read(season.fresh.RISK))
        with patch.object(mpc, "Fragments", priors):
            return kind(mpc.BANK, raw, coverage=rank, variant="elastic", budget=28,
                        prior_examples=examples)

    if case == "identical":
        assigned = _read(shared.PLAN)["practice"]
        key = assigned[0]
        source = _read(shared.SOURCE)
        expected = [_read(shared.ROOT / (k + ".json.gz"))["rows"][0] for k in ("actual", "shuffled")]
        assert all(key["id"] == v["shot"]["id"] for v in expected)
        snapshot = changed.physical.weights(shared.SOURCE)
        held = {c["id"] for c in assigned}
        examples = _read(shared.CACHE)
        bank = changed.load_rows(shared.SOURCE)
        with np.load(snapshot) as f:
            serial = int(f["serial"])
        bank_hash = source["rows"][-1]["memory"]["after"]

        def make():
            models = [actor(k, examples) for k in (shared.parent.Player, shared.ShuffledPlayer)]
            install(models, bank, bank_hash, serial)
            return models

        sources = [shared.PLAN, shared.SOURCE, snapshot, shared.CACHE,
                   shared.ROOT / "actual.json.gz", shared.ROOT / "shuffled.json.gz"]
        return make, key, expected[0]["shot"], expected, sources

    p = _read(changed.PLAN)
    spec = next(z for z in p["cases"] if z["card"]["id"] == 7932)
    _, cfg = changed.starting(p)
    factual, serial, bank, labels = cfg[spec["index"]]
    held = {c["id"] for c in _read(changed.source.PLAN)["practice"]}

    def make():
        models = [actor(changed.AuditPlayer, labels) for _ in range(2)]
        for model, mask in zip(models, (None, []), strict=True):
            model.uses.restrict(mask, labels)
        install(models, bank, spec["learned_bank"], serial)
        return models

    sources = [changed.PLAN, changed.LIVE, changed.physical.weights(changed.LIVE),
               changed.MID, changed.physical.weights(changed.MID), changed.source.PLAN]
    return make, spec["card"], factual["shot"], [factual, None], sources


def install(models, bank, expected, serial):
    for a in models:
        a.priors.online.clear()
        a.priors.online.extend((s.copy(), g.copy(), k) for s, g, k in bank)
        a.serial = serial
        if a.priors.digest() != expected:
            raise ValueError("Changed TT204/205 entrance motor bank")


def ordinary(a, res, ready, card, shot, raw, player, trace):
    read = mpc.observed

    def observed(eye, tick, frames, q):
        x = read(eye, tick, frames, q)
        trace.record(pair.Trace.exposure(frames) if frames is not None else None, q, x)
        return x

    with patch.object(mpc, "observed", observed), trace.trials(player.engine):
        return mpc.play(a, *res, ready, card, shot, raw, player, course.OPTIC, "live", CAP)


def clean(row):
    return {**{k: v for k, v in row.items() if k not in ("runtime_cpu_s", "planner")},
            "planner": {k: v for k, v in row["planner"].items() if not k.endswith("_cpu_s")}}


def assurance(player, path, trace):
    values = [[m, list(q), b] for m, q, b in player.uses.history]
    return dict(trace=trace.result(), bank=course.save(player, path),
                causal_outcomes=digest_json(values), outcomes=len(values),
                rng=digest_json(player.rng.bit_generator.state), serial=player.serial,
                mask_reads=digest_json(getattr(player.uses, "looks", None)))


def native(case, modes):
    ready = _read(mpc.BANK.with_suffix(".json"))["ready"]
    with np.load(mpc.BANK) as f:
        raw = mpc.DeepField(f, "local")
    create, card, shot, previous, sources = build(case, raw)
    outputs = {}
    pair.helper()  # warm optional compilation outside timed full points
    with enabled(), mpc.centered(ready), TemporaryDirectory(prefix="tt212-proof-") as d:
        a = mpc.arena()
        res = mpc.resources(a)
        try:
            for mode in modes:
                players = create()
                traces = [pair.Trace(), pair.Trace()]
                try:
                    cp, wall = process_time(), perf_counter()
                    if mode == "ordinary":
                        rows = [ordinary(a, res, ready, card, shot, raw, p, t)
                                for p, t in zip(players, traces, strict=True)]
                        counts = dict(physical_steps=sum(len(r["actions"]) for r in rows),
                                      stereo_exposures=sum(t.exposures for t in traces))
                    else:
                        rows, counts = pair.play(a, *res, ready, card, shot, raw, players, course.OPTIC,
                                                 CAP, fresh=mpc.arena, trace=traces, cache=mode == "paired")
                    cpu, elapsed = process_time() - cp, perf_counter() - wall
                    proofs = [assurance(p, Path(d) / f"{mode}-{i}.npz", trace)
                              for i, (p, trace) in enumerate(zip(players, traces, strict=True))]
                    result = dict(wall_s=elapsed, cpu_s=cpu, counters=counts, verification=proofs,
                                  rows=[clean(r) for r in rows])
                    outputs[mode] = result
                    print(case, mode, [r["score"]["learner"] for r in rows],
                          round(cpu, 3), round(elapsed, 3), counts, flush=True)
                finally:
                    for p in players:
                        p.close()
        finally:
            res[0].close()
            a.close()

    expected = outputs.get("ordinary")
    if expected is not None:
        for mode, got in outputs.items():
            if got is expected:
                continue
            for i, (a, b) in enumerate(zip(expected["rows"], got["rows"], strict=True)):
                different = [k for k in a if digest_json(a[k]) != digest_json(b[k])]
                if different:
                    raise ValueError(f"Changed {case} arm {i} fields {different}")
            if expected["verification"] != got["verification"]:
                raise ValueError("Causal observations, label histories, RNG or checkpoint bytes differ")
            got["exact"] = True
            got["cpu_saved_percent"] = 100 * (1 - got["cpu_s"]/expected["cpu_s"])
            got["wall_saved_percent"] = 100 * (1 - got["wall_s"]/expected["wall_s"])
        for i, old in enumerate(previous):
            if old is None:
                continue
            current = expected["rows"][i]
            for key in ("actions", "events", "placements", "score", "memory"):
                if digest_json(current[key]) != digest_json(old[key]):
                    raise ValueError(f"Changed historical reference {case} {i} field {key}")
    main = outputs.get("paired") or next(iter(outputs.values()))
    rows = main["rows"]
    indices = [i for i, (a, b) in enumerate(zip(rows[0]["actions"], rows[1]["actions"]))
               if pair.bits(np.asarray(a)) != pair.bits(np.asarray(b))]
    first = indices[0] if indices else None
    if case == "identical" and (first is not None or not rows[0]["score"]["learner"]):
        raise ValueError("TT204 no-divergence positive control failed")
    if case == "divergent":
        if first is None or rows[0]["score"]["learner"] <= rows[1]["score"]["learner"]:
            raise ValueError("TT205 actual divergence/score separation absent")
        full, masked = (r["placements"]["delivered"] for r in rows)
        if any(full[0][k] != masked[0][k] for k in ("far_contact", "near_bounce")):
            raise ValueError("TT205 offered different opening balls")
        if not full[0]["near_landed"] or not full[1]["near_bounce"] or masked[0]["near_landed"]:
            raise ValueError("TT205 independent actual-answer separation was not reproduced")
    if "paired" in outputs and outputs["paired"]["counters"].get("fork_tick") != first:
        raise ValueError("Physical fork did not occur at first distinct clipped command")
    result = dict(schema=1, case=case, release=card["id"], card=card, cap=CAP,
                  first_different_tick=first, toolchain=dict(mujoco=pair.mujoco.__version__),
                  inputs={str(v): _hash(v) for v in (*sources, mpc.BANK, course.OPTIC, course.PRACTICE,
                                                   season.fresh.RISK, pair.native.CPP,
                                                   Path(pair.__file__), Path(pair.__file__).with_suffix(".cpp"),
                                                   Path(__file__))},
                  modes=outputs)
    ROOT.mkdir(exist_ok=True, parents=True)
    _write(ROOT / f"{case}.json.gz", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, "all"), default="all")
    parser.add_argument("--modes", nargs="+", choices=("ordinary", "paired", "physics-only"))
    args = parser.parse_args()
    for case in CASES if args.case == "all" else (args.case,):
        native(case, args.modes or (("paired", "ordinary") if case == "divergent" else ("ordinary", "paired")))
