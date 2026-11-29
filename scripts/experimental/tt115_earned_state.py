"""Test gained motor skill after the exact same physical prefix and fresh future opponent draws."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt37_opponent as opponent
from . import tt107_resume_interception as previous
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt39_carry_joints import Carried
from .tt54_training_speedups import enabled

ROOT = Path("artifacts/tt115_earned_state")
PLAN = ROOT / "course.json"
DATA = ROOT / "paired.json.gz"
HORIZON = 12
course, season = previous.course, previous.season
mpc = course.mpc
SOURCES = [(previous.ROOT / "after-first.json.gz", 0), (previous.previous.SOURCE, 9)]


def plan():
    ROOT.mkdir(exist_ok=True)
    rng = np.random.default_rng(11530724)
    cases = []
    for path, index in SOURCES:
        d = _read(path)
        c, r = d["cards"][index], d["rows"][index]
        if (
            r["memory"]["before"]
            != _read(previous.CARRY)["rows"][-1]["memory"]["after"]
        ):
            raise ValueError("Prefixes must start with exactly the same acquired bank")
        for reached in (3, 12):
            for seed in rng.integers(1, 2**30, size=4):
                cases.append(
                    dict(
                        source=str(path),
                        index=index,
                        card=c,
                        at=reached,
                        seed=int(seed),
                    )
                )
    doc = dict(
        cases=cases,
        horizon=HORIZON,
        files={str(p): _hash(p) for p, _ in SOURCES},
        prior=_hash(previous.CARRY),
        rule="Use the two previously verified 63/67-return points from the same checkpoint as two selected initial conditions. Reproduce every command and event until the third or twelfth earned return. After the reward, retain the acquired joint bank or restore its prepoint version, holding future updates off in both arms. Preserve every request already issued, then use one of four new independent streams for future reactive draws. Count up to 12 further actual own returns. These paired, selected prefixes assess acquired skill at fixed physical states; no suffix is a qualifying whole game. Selection of these long points limits population inference.",
    )
    if PLAN.exists() and _read(PLAN) != doc:
        raise ValueError("Changed fork assignments")
    _write(PLAN, doc)


def point(arena, res, model, raw, doc, case, row, card, original_bank, serial, retain):
    model.priors.online.clear()
    model.priors.online.extend(original_bank)
    model.serial = serial
    reached = case["at"]
    switched = {}
    old = model.priors.keep
    base_draw = opponent.draw

    def learn(tape, leg):
        if switched:
            return 0
        learned = old(tape, leg)
        if leg[-1] == reached:
            switched.update(
                tick=tape[-1][0],
                n_requested=len(arena.partner.requests),
                earned=model.priors.digest(),
                earned_here=learned,
                prefix_event_sha256=digest_json(arena.events),
            )
            if not retain:
                model.priors.online.clear()
                model.priors.online.extend(original_bank)
        return learned

    def draw(c, j, protocol, rng):
        return base_draw(
            dict(c, reply_seed=case["seed"]) if switched else c, j, protocol, rng
        )

    with (
        patch.object(model.priors, "keep", learn),
        patch.object(opponent, "draw", draw),
    ):
        r = mpc.play(
            arena,
            *res,
            doc["ready"],
            card,
            row["shot"],
            raw,
            model,
            course.OPTIC,
            "live",
            2 * (reached + HORIZON),
        )
    t = switched["tick"]
    reference = [e for e in row["events"] if e["step"] <= t + 1]
    if r["actions"][: t + 1] != row["actions"][: t + 1] or switched[
        "prefix_event_sha256"
    ] != digest_json(reference):
        raise ValueError(
            "Prefix did not reproduce the archived physical actions and events"
        )
    for j, q in enumerate(r["placements"]["requested"]):
        c = card if j < switched["n_requested"] else dict(card, reply_seed=case["seed"])
        if q["target"] != list(base_draw(c, j, "random", None)[0]):
            raise ValueError("Draw mismatch")
    n = r["score"]["learner"] - reached
    if not 0 <= n <= HORIZON:
        raise ValueError("Unsettled or overlong suffix")
    return dict(
        switch=switched,
        additional=n,
        at_horizon=n == HORIZON,
        actions=r["actions"],
        events=r["events"],
        placements=r["placements"],
        score=r["score"],
        memory=r["memory"],
        cpu_s=r["runtime_cpu_s"],
    )


def run():
    d = _read(PLAN)
    sources = {p: _read(Path(p)) for p, h in d["files"].items() if _hash(Path(p)) == h}
    if len(sources) != len(d["files"]) or _hash(previous.CARRY) != d["prior"]:
        raise ValueError("Changed source")
    receipt = _read(DATA) if DATA.exists() else dict(plan=_hash(PLAN), rows=[])
    if receipt["plan"] != _hash(PLAN):
        raise ValueError("Different assay")
    ready = sources[d["cases"][0]["source"]]["ready"]
    rank = season.fresh.shot.Coverage(_read(season.fresh.RISK))
    with np.load(mpc.BANK) as f:
        raw = mpc.DeepField(f, "local")
    held = {c["card"]["id"] for c in d["cases"]}
    prior = _read(previous.CARRY)
    with enabled(), mpc.centered(ready):
        arena = mpc.arena()
        res = mpc.resources(arena)
        with patch.object(
            mpc,
            "Fragments",
            lambda file, engine: Carried(
                file, engine, practice=[course.PRACTICE], held=held
            ),
        ):
            model = season.Player(
                mpc.BANK, raw, coverage=rank, variant="elastic", budget=28
            )
        try:
            course.resume(
                model,
                previous.CARRY.with_suffix("").with_suffix(".npz"),
                dict(prior, rows=[None] * prior["parent_serial"] + prior["rows"]),
            )
            bank, serial = tuple(model.priors.online), model.serial
            for i, case in enumerate(d["cases"]):
                if i < len(receipt["rows"]):
                    continue
                source = sources[case["source"]]
                row = source["rows"][case["index"]]
                card = case["card"]
                outcomes = {}
                for label in ("retained", "restored"):
                    outcomes[label] = point(
                        arena,
                        res,
                        model,
                        raw,
                        source,
                        case,
                        row,
                        card,
                        bank,
                        serial,
                        label == "retained",
                    )
                if outcomes["retained"]["switch"] != outcomes["restored"]["switch"]:
                    raise ValueError("Branches did not match")
                receipt["rows"].append(dict(case=case, **outcomes))
                _write(DATA, receipt)
                print(
                    i + 1,
                    card["id"],
                    case["at"],
                    [v["additional"] for v in outcomes.values()],
                    flush=True,
                )
        finally:
            model.close()
            res[0].close()
            arena.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "run"))
    a = p.parse_args()
    plan() if a.stage == "plan" else run()
