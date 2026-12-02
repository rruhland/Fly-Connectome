"""Prospective carried online versus frozen play on distinct opposite-end measured releases."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt287_ordinary_cell_learning as game, tt296_online_retention as prior
from . import tt301_rotated_releases as population
from .tt19_view_full_game import digest_json
from .tt31_curriculum import card
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt307_carried_transfer")
PLAN = ROOT / "protocol.json"
SEED = 307021226
SOURCE = prior.FIFO
N, N_TEST = 12, 8
ROLES = ("live", "frozen", "before", "after")


def tape(role):
    return ROOT / (role + ".json.gz")


def seal():
    if PLAN.exists():
        p = _read(PLAN)
        if any(_hash(Path(k)) != v for k,v in p["inputs"].items()):
            raise ValueError("Sealed starting evidence changed")
        return p
    ref = population.reference
    p301 = population.seal()
    earlier = ref.checked()
    recordings = population.measured_launches(ref.FEEDS)
    _, _, used, denied, bounds, _ = ref.candidate_pool()
    for c in p301["cards"] + earlier["assessment"]:
        denied.add(c["id"])
        used.update((c["seed"], c["reply_seed"]))
    eligible = [i for i in population.eligible(recordings, denied, bounds) if i % 2 == 1]
    rng = np.random.default_rng(SEED)

    def unused_seed():
        while (key := int(rng.integers(1, 2**30))) in used:
            continue
        used.add(key)
        return key

    def deck(ids):
        return [dict(card(int(i), "full", j, unused_seed()), opening="random", profile="reach",
                     reply_seed=unused_seed()) for j,i in enumerate(ids)]

    ids = rng.choice(eligible, N+N_TEST, replace=False)
    course, exam = deck(ids[:N]), deck(ids[N:])
    sources = (SOURCE, game.weights(SOURCE), population.PLAN, ref.PLAN, game.FEEDS,
               Path(game.opponent.__file__), Path(population.__file__))
    p = dict(seed=SEED, practice=course, assessment=exam, ready=p301["ready"], cap=game.CAP,
             eligible_odd=len(eligible), inputs={str(x): _hash(x) for x in sources},
             shots={str(i): population.rotate(recordings[i]) for i in ids},
             min_practice_starts=N, dose=10**8,
             design="Twelve distinct ordinary physical starts, same order and same independent draws, online "
                    "with uninterrupted memory versus frozen at the actual TT296 recent-only checkpoint. "
                    "Both endpoints assessed frozen on eight assigned and unplayed starts. Every start counts. "
                    "Odd original recording IDs separate this cohort from simultaneous learning experiments. "
                    "Compare original and attained banks, matched actual arrivals, natural points and far failures.")
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(PLAN,p)
    return p


def run(role):
    p = seal()
    source = tape("live") if role == "after" else SOURCE
    if role == "after":
        verify("live", p)
    deck = p["practice" if role in ("live", "frozen") else "assessment"]
    # The previous evaluator selects deck by mode; provide both keys in the
    # separate frozen-control plan so it assesses the same twelve training starts.
    plan = PLAN
    if role == "frozen":
        plan = ROOT/"frozen-plan.json"
        ctrl = dict(p, assessment=deck)
        if plan.exists() and digest_json(ctrl) != digest_json(_read(plan)):
            raise ValueError("Changed paired twelve-start control")
        if not plan.exists():
            _write(plan, ctrl)
    def measurements(path):
        if Path(path) != game.FEEDS:
            raise ValueError("Unexpected release data source")
        return {int(k): v for k,v in p["shots"].items()}
    with (patch.object(game.MP,"measured_launches",measurements), patch.object(game,"FORKS",()),
          patch.object(game,"checked",lambda:p)):
        game.evaluate(role=role, plan=plan, path=tape(role), source=source, draw_count=len(deck), live=role=="live")
    verify(role,p)


def verify(role, p):
    d = _read(tape(role))
    source = tape("live") if role == "after" else SOURCE
    start = _read(source)["rows"][-1]["memory"]["after"]
    cards = p["practice" if role in ("live","frozen") else "assessment"]
    plan = ROOT/"frozen-plan.json" if role=="frozen" else PLAN
    if (d["cards"]!=cards or d["carry_sha256"]!=_hash(source) or d["plan_sha256"]!=_hash(plan)
        or d["checkpoint_sha256"]!=_hash(game.weights(tape(role))) or d["cap"]!=game.CAP):
        raise ValueError("Wrong assessment basis or checkpoint")
    state=start
    for c,r in zip(cards,d["rows"],strict=True):
        if (r["memory"]["before"] != state or r["shot"]!=p["shots"][str(c["id"])]
            or (role!="live" and r["memory"]["after"]!=start)):
            raise ValueError("Wrong carried state or initial physical release")
        state=r["memory"]["after"]
    return d


def report():
    p=seal()
    out={}
    for a,b in (("frozen","live"),("before","after")):
        xa,xb=(verify(role,p) for role in (a,b))
        rows=[]
        for c,x,y in zip(xa["cards"],xa["rows"],xb["rows"],strict=True):
            rows.append(dict(id=c["id"],scores=[r["score"]["learner"] for r in (x,y)],
                             far=[r["score"]["opponent"] for r in (x,y)],same=game.same_offers(x,y)))
        branch={}
        for role,doc in ((a,xa),(b,xb)):
            counts=[r["score"]["learner"] for r in doc["rows"]]
            branch[role]=dict(own=counts, total=sum(counts), far=sum(r["score"]["opponent"] for r in doc["rows"]),
                              median=float(np.median(counts)),at_least={k:sum(v>=k for v in counts) for k in (1,5,15,30,100)},
                              stored=sum(r["planner"].get("credited_fragments",0) for r in doc["rows"]))
        flips=Counter(tuple(k["near_paid"]) for r in rows for k in r["same"])
        out[a+"_"+b]=dict(groups=branch,rows=rows,exact_payoff={str(k):v for k,v in flips.items()})
    _write(ROOT/"results.json",out)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal",*ROLES,"report"))
    which=parser.parse_args().stage
    if which=="seal":
        seal()
    elif which=="report":
        report()
    else:
        run(which)
