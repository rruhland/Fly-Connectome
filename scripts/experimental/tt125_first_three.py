"""Remove only the earliest earned movements from prospectively assigned ordinary games."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt111_continual_retention as parent
from . import tt119_short_experience as banks
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt39_carry_joints import Carried
from .tt39_rally_witness import witness
from .tt49_cumulative_memory import identical, load_rows
from .tt54_training_speedups import enabled
from .tt80_course_report import matched_subset
from .tt111_course_report import paired_delta, validate
from .tt120_native_continuation import ContinuePlayer

ROOT = Path("artifacts/tt125_first_three")
PLAN = ROOT / "protocol.json"
RECEIPT = ROOT / "counterfactuals.json.gz"
course, season = parent.course, parent.season
mpc = course.mpc


def previous_states(start, final, rows, serial):
    n = sum(r["planner"].get("credited_fragments", 0) for r in rows)
    if n >= len(final):
        raise ValueError("An entire memory window was removed")
    overlap = len(final) - n
    if not all(
        identical(a, b) for a, b in zip(start[-overlap:], final[:overlap], strict=True)
    ):
        raise ValueError("Broken memory overlap")
    model = banks.bank_model(start, serial)
    cursor = overlap
    for i, row in enumerate(rows):
        previous = list(model.priors.online)
        if model.priors.digest() != row["memory"]["before"]:
            raise ValueError("Different initial memory")
        count = row["planner"].get("credited_fragments", 0)
        new = final[cursor : cursor + count]
        if any(v[2][:2] != ("live", serial + i + 1) for v in new):
            raise ValueError("Experience attributed to the wrong game")
        model.priors.online.extend(new)
        if model.priors.digest() != row["memory"]["after"]:
            raise ValueError("Incorrect reconstruction of carrying")
        yield previous
        cursor += count


def changed_point(arena, res, model, raw, ready, case, row, bank, serial, at):
    model.priors.online.clear()
    model.priors.online.extend(bank)
    model.serial = serial
    switch = {}
    keep = model.priors.keep

    def learn(tape, label):
        credited = keep(tape, label)
        if label[-1] == at:
            if switch:
                raise ValueError("Duplicate landmark")
            switch.update(
                tick=tape[-1][0],
                original_earned=model.priors.digest(),
                events=digest_json(arena.events),
            )
            model.priors.online.clear()
            model.priors.online.extend(bank)
        return credited

    with patch.object(model.priors, "keep", learn):
        counter = mpc.play(
            arena, *res, ready, case, row["shot"], raw, model, course.OPTIC, "live", 240
        )
    tick = switch["tick"]
    prefix = [e for e in row["events"] if e["step"] <= tick + 1]
    if (
        row["actions"][: tick + 1] != counter["actions"][: tick + 1]
        or digest_json(prefix) != switch["events"]
        or row["memory"]["before"] != counter["memory"]["before"]
    ):
        raise ValueError("No exact common history at the third earned return")
    validate(case, counter)
    return dict(
        counter=counter,
        switch=switch,
        common_prefix_sha=digest_json(row["actions"][: tick + 1]),
    )


def run(end):
    design = _read(PLAN)
    if _hash(parent.PLAN) != design["source"]:
        raise ValueError("Changed original course")
    data = _read(RECEIPT) if RECEIPT.exists() else dict(plan=_hash(PLAN), games=[])
    if data["plan"] != _hash(PLAN):
        raise ValueError("Changed intervention")
    source = lambda n: parent.ROOT / f"live-{n:02}.json.gz"
    doc = _read(source(end))
    if doc["cards"][96:120] != design["practice"] or len(doc["rows"]) != end:
        raise ValueError("Expected stable completed source block")
    rank = season.fresh.shot.Coverage(_read(season.fresh.RISK))
    with np.load(mpc.BANK) as f:
        raw = mpc.DeepField(f, "local")
    with enabled(), mpc.centered(doc["ready"]):
        arena = mpc.arena()
        res = mpc.resources(arena)
        with patch.object(
            mpc,
            "Fragments",
            lambda file, engine: Carried(
                file,
                engine,
                practice=[course.PRACTICE],
                held={c["id"] for c in doc["cards"]},
            ),
        ):
            model = ContinuePlayer(
                mpc.BANK, raw, variant="elastic", budget=28, coverage=rank
            )
        try:
            for first in range(96, end, 12):
                start, final = load_rows(source(first)), load_rows(source(first + 12))
                with np.load(source(first).with_suffix("").with_suffix(".npz")) as w:
                    serial = int(w["serial"])
                rows = doc["rows"][first : first + 12]
                for i, (row, bank) in enumerate(
                    zip(rows, previous_states(start, final, rows, serial), strict=True)
                ):
                    index = first + i - 96
                    if index < len(data["games"]):
                        continue
                    c = design["practice"][index]
                    score = validate(c, row)["learner"]
                    result = dict(
                        index=index + 97,
                        card=c,
                        ordinary=score,
                        factual_events=digest_json(row["events"]),
                    )
                    if score >= design["reached"]:
                        result.update(
                            changed_point(
                                arena,
                                res,
                                model,
                                raw,
                                doc["ready"],
                                c,
                                row,
                                bank,
                                serial + i,
                                design["reached"],
                            )
                        )
                    data["games"].append(result)
                    _write(RECEIPT, data)
                    print(
                        result["index"],
                        c["id"],
                        score,
                        result.get("counter", row)["score"]["learner"],
                        flush=True,
                    )
        finally:
            model.close()
            res[0].close()
            arena.close()


def replay(index):
    snapshot = 108 if index <= 108 else 120
    doc = _read(parent.ROOT / f"live-{snapshot}.json.gz")
    g = _read(RECEIPT)["games"][index - 97]
    factual = doc["rows"][index - 1]
    if g["index"] != index or g["factual_events"] != digest_json(factual["events"]):
        raise ValueError("Different source point")
    for name, row in (("ordinary", factual), ("restore", g["counter"])):
        target = ROOT / f"{index}-{name}.json"
        source = ROOT / f"{index}-{name}-source.json.gz"
        _write(
            source,
            dict(ready=doc["ready"], cards=[g["card"]], rows=[row], switch=g["switch"]),
        )
        witness(source, g["card"]["id"], target, False, 0)


def report():
    origin = _read(parent.ROOT / "live-120.json.gz")["rows"][96:120]
    d = _read(RECEIPT)
    if len(d["games"]) != 24 or d["plan"] != _hash(PLAN):
        raise ValueError("Incomplete intervention course")
    at = _read(PLAN)["reached"]
    scores = []
    cases = []
    reached = []
    post_landmark = [[], []]
    for r, g in zip(origin, d["games"], strict=True):
        if digest_json(r["events"]) != g["factual_events"]:
            raise ValueError("Changed original point")
        s = g["ordinary"]
        counter = g.get("counter", r)
        t = validate(g["card"], counter)["learner"]
        scores.append(s - t)
        if s >= at:
            reached.append(s - t)
            for target, row in zip(post_landmark, (counter, r), strict=True):
                target.append(
                    dict(
                        actions=row["actions"],
                        placements=dict(delivered=row["placements"]["delivered"][at:]),
                    )
                )
        cases.append(
            dict(
                index=g["index"],
                release=g["card"]["id"],
                ordinary=s,
                reverted=t,
                switch_tick=g.get("switch", {}).get("tick"),
                opponent_ordinary=r["score"]["opponent"],
                opponent_reverted=counter["score"]["opponent"],
                same_incoming=matched_subset([counter], [r]),
            )
        )
    _write(
        ROOT / "report.json",
        dict(
            n=24,
            landmark=len(reached),
            all_games=paired_delta(scores),
            among_reached=paired_delta(reached) if reached else None,
            after_landmark_same_incoming=matched_subset(*post_landmark),
            groups={
                name: dict(
                    own=sum(c[name] for c in cases),
                    opponent=sum(c["opponent_" + name] for c in cases),
                    median=float(np.median([c[name] for c in cases])),
                    five=sum(c[name] >= 5 for c in cases),
                    fifteen=sum(c[name] >= 15 for c in cases),
                    zero=sum(c[name] == 0 for c in cases),
                    best=max(c[name] for c in cases),
                )
                for name in ("ordinary", "reverted")
            },
            games=cases,
            source=_hash(RECEIPT),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("run", "report", "replay"))
    p.add_argument("--game", type=int, choices=range(97, 121), default=107)
    p.add_argument("--end", type=int, choices=(108, 120), default=120)
    a = p.parse_args()
    if a.phase == "run":
        run(a.end)
    elif a.phase == "replay":
        replay(a.game)
    else:
        report()
