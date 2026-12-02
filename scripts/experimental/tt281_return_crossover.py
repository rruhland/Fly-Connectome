"""Cross the opening stroke's memory with the memory used for the remainder of a real point."""
from argparse import ArgumentParser, Namespace
from collections import deque
from copy import copy
from pathlib import Path
from unittest.mock import patch

from . import tt275_wing_exposure as course
from . import tt279_wing_diagnosis as chronology
from .tt4_transfer_trial import _read, _write, _hash
from .tt49_cumulative_memory import load_rows
from .tt29_endurance import audit
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt281_return_crossover")
PLAN = ROOT / "protocol.json"
BANKS = {"before": course.SOURCE, "after": course.OUT}
TAPES = {"before": chronology.BEFORE, "after": chronology.AFTER}


def seal():
    ROOT.mkdir(exist_ok=True, parents=True)
    diagnosis = _read(chronology.OUT)
    cases = {r["id"]: r["earliest_response_fork_on_prefix"]["leg"] + 1
             for r in diagnosis["games"] if r["id"] in diagnosis["lost_games"]}
    deck = [c for c in _read(course.PLAN)["assessment"] if c["id"] in cases]
    if len(deck) != 4 or set(cases) != set(diagnosis["losses_started_with_two_paid_but_nonidentical_responses"]):
        raise ValueError("Need all four shortened games with a matched legal but changed departure")
    plan = dict(assessment=deck, after_own_return={str(j):n for j,n in cases.items()},
                archive={role:_hash(path) for role,path in TAPES.items()},
                banks={role:_hash(path) for role,path in BANKS.items()},
                question="Does an earlier legal departure, including the body state it leaves, explain the shortened game "
                         "under either downstream memory, or does the later selection matter? Cross both frozen motor "
                         "memories on every shortened TT275 full start, after its earliest shared but physically different "
                         "scored return. The switch is an experimental public-reward-count assignment. Play all points "
                         "forward with the stock opponent and normal limit. Check every prefix command and referee event. "
                         "This retrospective causal comparison cannot establish a general rule for choosing actions.")
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Original crossover assignment changed")
    _write(PLAN, plan)


def run(role):
    plan = _read(PLAN)
    other = "after" if role == "before" else "before"
    if any(_hash(path) != plan["banks"][key] for key,path in BANKS.items()):
        raise ValueError("Changed checkpoint")
    rows = load_rows(BANKS[other])
    expected = _read(BANKS[other])["rows"][-1]["memory"]["after"]
    game = course.GAME
    engine = game.prior.mpc.play

    def crossover(*args, **kwargs):
        arena, card, model = args[0], args[7], args[10]
        threshold = plan["after_own_return"][str(card["id"])]
        later = copy(model.priors)
        later.online = deque(rows, maxlen=len(rows))
        if hasattr(later, "stamp"):
            later.stamp = None
        if later.digest() != expected:
            raise ValueError("Wrong downstream membership")
        exchange, decide = arena.exchange, model.step
        score, ticks, boundary = 0, 0, None

        def step(*a, **kw):
            if score < threshold:
                return decide(*a, **kw)
            with patch.object(model, "priors", later):
                return decide(*a, **kw)

        def stream(*a, **kw):
            nonlocal score, ticks, boundary
            result = exchange(*a, **kw)
            ticks += 1
            for event in result[-1]["events"]:
                if event["kind"] == "legal_return" and event["side"] == 1:
                    score = audit(arena.events, opening_side=1)["learner"]
                    if score == threshold:
                        boundary = ticks
            return result

        with patch.object(model, "step", step), patch.object(arena, "exchange", stream):
            data = engine(*args, **kwargs)
        if boundary is None or later.digest() != expected:
            raise ValueError("Unreached or mutated downstream memory")
        data["crossover"] = dict(first=role, later=other, count=threshold,
                                 switch_tick=boundary, later_memory=expected)
        return data

    path = ROOT / f"{role}-first.json.gz"
    options = Namespace(n=len(plan["assessment"]), mode="frozen", deck="assessment", cap=240,
                        feeds=course.FEEDS, resume=path.exists())
    with patch.object(game, "full", course.FAR), patch.object(game.prior.mpc, "play", crossover):
        game.evaluate(options, BANKS[role], PLAN, path)


def report():
    p = _read(PLAN)
    cases = {}
    for role in BANKS:
        ref = _read(TAPES[role])
        rows = {r["shot"]["id"]:r for r in ref["rows"]}
        cross = _read(ROOT / f"{role}-first.json.gz")
        if cross["cards"] != p["assessment"] or len(cross["rows"]) != len(cross["cards"]):
            raise ValueError("Incomplete assigned crossovers")
        for c,r in zip(cross["cards"], cross["rows"], strict=True):
            j = c["id"]
            orig = rows[j]
            end = r["crossover"]["switch_tick"]
            if r["actions"][:end] != orig["actions"][:end]:
                raise ValueError("Commands diverged before switch")
            def prefix(row):
                return [e for e in row["events"] if e["time"] <= end/60 + 1e-8]
            if audit(prefix(r), opening_side=1)["learner"] != r["crossover"]["count"]:
                raise ValueError("Switch must follow the designated arm stroke and its legal landing")
            if digest_json(prefix(r)) != digest_json(prefix(orig)):
                raise ValueError("Native prefix differs")
            common = chronology.compare(c, orig, r)
            cases.setdefault(j,{})[role] = dict(native=orig["score"]["learner"], crossed=r["score"]["learner"],
                   native_far=orig["score"]["opponent"], crossed_far=r["score"]["opponent"],
                   switch_tick=end, common_prefix=common["prefix"], next_different_arrival=common["next_different_arrival"],
                   first_different_command=next((i for i,(a,b) in enumerate(zip(r["actions"],orig["actions"])) if a!=b),None))
    _write(ROOT/"results.json",dict(cases=cases))


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal", "before", "after", "report"))
    stage=parser.parse_args().stage
    if stage=="seal": seal()
    elif stage=="report": report()
    else: run(stage)
