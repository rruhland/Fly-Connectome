"""Test the unchanged late-repair policy on a second, independent opponent roster."""
from argparse import ArgumentParser
from multiprocessing import Value
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt437_terminal_learning as experiment
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

course = experiment.course
ROOT = experiment.ROOT/"confirmation"
wide_draw = course.C.core.draw


def enrollment():
    path = ROOT/"protocol.json"
    if path.exists():
        specification = _read(path)
        assert specification["model"] == _hash(experiment.ROOT/"model.json")
        return specification
    ROOT.mkdir(exist_ok=True)
    pool = course.C.mixed.h.old.base.low.pool
    measured = pool.measured_launches(course.G.FEEDS)
    _, _, seeds, seen, bounds, _ = pool.reference.candidate_pool()
    paths = set(course.G.manifests(before=438))
    for stem in ("tt435_sequential_effects","tt433_local_seed_learning"):
        paths.update(Path("artifacts",stem).glob("*plan.json"))
    for src in paths:
        for row in course.G.fresh.records(_read(src)):
            rid = row.get("id", row.get("release"))
            if isinstance(rid,int):
                seen.add(rid)
            seeds.update(row[k] for k in ("seed","reply_seed") if isinstance(row.get(k),int))
    def fingerprint(rid):
        return digest_json({k:v for k,v in pool.rotate(measured[rid]).items() if k!="id"})
    shapes = {fingerprint(i) for i in seen if i in measured}
    eligible = []
    for i in sorted(pool.eligible(measured,seen,bounds)):
        if i%16 == 10 and fingerprint(i) not in shapes:
            shapes.add(fingerprint(i))
            eligible.append(i)
    rng = np.random.default_rng(437771)
    def seed():
        while (n:=int(rng.integers(1,2**30))) in seeds:
            pass
        seeds.add(n)
        return n
    decks = {}
    ids = rng.permutation(eligible).tolist()
    for regime,n,draw in [("central",24,course.C.central_draw),("wider",12,wide_draw)]:
        cards = [dict(pool.card(i,"full",j,seed()),opening="random",profile="reach",reply_seed=seed())
                 for j,i in enumerate(ids[:100])]
        ids = ids[100:]
        cards.sort(key=lambda c:draw(c,0)[0])
        cards=[cards[int(j)] for quartile in np.array_split(np.arange(len(cards)),4)
               for j in rng.choice(quartile,n//4,replace=False)]
        rng.shuffle(cards)
        cards=[dict(c,index=j) for j,c in enumerate(cards)]
        decks[regime]=dict(assessment=cards,shots={str(c["id"]):pool.rotate(measured[c["id"]]) for c in cards})
    spec=dict(model=_hash(experiment.ROOT/"model.json"),decks=decks,
              comparison="Compare G5 with both earned local corrections against G5 alone. "
              "One naturally ending physical point per role on all assignments, no refitting or early cutoff. "
              "Compare legal returns, powered replies, zeroes, median, paired differences and full starting identity.")
    _write(path,spec)
    return spec


def run(world,spec,regime,role):
    deck=spec["decks"][regime]
    model=_read(experiment.ROOT/"model.json")
    lessons=model["lessons"] if role=="learned" else []
    w=np.asarray(_read(experiment.SEED_MAP)["weights"]).reshape(course.SHAPE)
    out=ROOT/f"{regime}-{role}.json.gz"
    rows=_read(out) if out.exists() else []
    assert [r["id"] for r in rows]==[c["id"] for c in deck["assessment"][:len(rows)]]
    draw=course.C.central_draw if regime=="central" else wide_draw
    with patch.object(course.C.core,"draw",draw):
        for card in deck["assessment"][len(rows):]:
            r,_=experiment.game(world,card,deck["shots"][str(card["id"])],w,lessons)
            assert r["point"]
            assert all(q["target"]==list(draw(card,q["leg"])) for q in r["placements"]["requested"])
            rows.append(dict(id=card["id"],**r))
            _write(out,rows)
    print(regime,role,[r["own"] for r in rows],flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("stage",choices=["seal","central","wider"])
    parser.add_argument("--role",choices=["seed","learned"],default="seed")
    parser.add_argument("--core",type=int,default=3)
    opts=parser.parse_args()
    plan=enrollment()
    if opts.stage!="seal":
        course.world_init([opts.core],Value("i",0))
        run(course.WORLD,plan,opts.stage,opts.role)
