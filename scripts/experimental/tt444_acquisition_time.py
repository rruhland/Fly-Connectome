"""Retrospective physical learning curve on the independently reached transferred opening."""
from argparse import ArgumentParser
from time import perf_counter

from . import tt444_conditional_prior as study
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


class WitnessBook(study.Book):
    def __init__(self, *args):
        super().__init__(*args)
        self.lookups = []

    def choose(self, key, feasible, rng, train):
        if train:
            raise ValueError("Practice outcomes must remain frozen during the retrospective replay")
        option, meta = super().choose(key, feasible, rng, train)
        self.lookups.append((key.copy(), feasible.copy(), option))
        return option, meta


def matches(book, lookups):
    # Held choices are deterministic; evaluate on the same causal history up to
    # the first differing choice. Whole-game reuse requires agreement on every choice.
    for key, feasible, old in lookups:
        choice, _ = study.Book.choose(book, key, feasible, None, False)
        if choice != old:
            return False
    return True


def evaluate(release=6497):
    deck = _read(study.ROOT / "held-plan.json")
    index, card = next((i, c) for i, c in enumerate(deck["assessment"]) if c["id"] == release)
    shot = deck["shots"][str(release)]
    path = study.path("practice", "cold")
    practice = _read(path)["rows"]
    baseline = study.bank()["rows"]
    book = WitnessBook(baseline)
    traces, curve = [], []
    live_clock = 0.
    probes = 0
    start = perf_counter()
    with study.b.world() as world:
        for n in range(len(practice) + 1):
            if n:
                prior = practice[n-1]
                live_clock += prior["events"][-1]["time"]
                probes += int(bool(prior["initial_probe"]))
                for z in prior["chosen"]:
                    if z["credited"]:
                        book.add(study.observation_from(z, prior["id"]))
            reused = next((j for j, (lookups, _) in enumerate(traces) if matches(book, lookups)), None)
            if reused is None:
                book.lookups = []
                row = study.point(world, card, shot, book, "cold", "held", index)
                score = row["score"]
                delivered = row["placements"]["delivered"]
                result = dict(own=score["learner"], far=score["opponent"],
                              opening_legal=bool(delivered and delivered[0]["near_landed"]), ticks=len(row["actions"]),
                              opening_powered=bool(len(delivered)>1 and delivered[0]["near_landed"]),
                              choices=[(q["public_index"], q["option"]) for q in row["chosen"]],
                              commands=digest_json(row["actions"]), events=digest_json(row["events"]),
                              placements=digest_json(row["placements"]))
                traces.append((book.lookups, result))
                reused = len(traces)-1
            curve.append(dict(practiced_points=n, actual_probes=probes, practiced_sim_seconds=live_clock,
                              trace=reused, own=traces[reused][1]["own"]))
    for index, role in [(0, "frozen"), (-1, "cold")]:
        row = next(r for r in _read(study.path("held", role))["rows"] if r["id"] == release)
        trace = traces[curve[index]["trace"]][1]
        assert trace["commands"] == digest_json(row["actions"])
        assert trace["events"] == digest_json(row["events"])
    _write(study.ROOT / f"acquisition-{release}.json",
           dict(release=release,practice_source=_hash(path),wall_seconds=perf_counter()-start,
                distinct_physical_games=len(traces),curve=curve,traces=[result for _,result in traces]))
    print([(x["practiced_points"], x["own"]) for x in curve], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--panel", action="store_true")
    if parser.parse_args().panel:
        deck = _read(study.ROOT / "held-plan.json")
        for card in sorted(deck["assessment"], key=lambda c: c["id"] == 6497):
            release = card["id"]
            if not (study.ROOT / f"acquisition-{release}.json").exists():
                evaluate(release)
    else:
        evaluate()
