"""Practice on positively commissioned physical wings and test the acquired bank on normal games."""
import argparse
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from . import tt268_wing_confirmation as prior, tt263_reactive_commission as commissioning
from .tt31_ready import centered
from .tt31_curriculum import card, opening_candidates
from .tt29_rally_physics import measured_launches
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt275_wing_exposure")
DESIGN = ROOT / "design.json"
PLAN = ROOT / "protocol.json"
SOURCE = prior.BANKS["carried"]
GAME, FAR = prior.GAME, prior.OPPONENT
OUT = ROOT / "practice.json.gz"
FEEDS = prior.previous.FEEDS
LIMITS = {"practice": {"left": 14, "right": 26}, "probe": {"left": 8, "right": 8}}


def seal():
    ROOT.mkdir(exist_ok=True, parents=True)
    base = prior.checked()
    shots = measured_launches(FEEDS)
    old = [prior.PLAN, *[Path(f) for f in base["pinned"] if f.endswith((".json", ".json.gz"))
                        and Path(f) not in (FAR.ATLAS, FAR.ROUTES, FEEDS)]]
    used = {c["id"] for f in old for c in prior.previous.enumerate_cards(_read(f))}
    used.update(_read(FAR.ATLAS)["source_releases"])
    def fingerprint(j):
        return tuple(v for k,v in sorted(shots[j].items()) if k != "id")
    unavailable = {fingerprint(j) for j in used if j in shots}
    available = []
    for row in sorted(opening_candidates(shots),key=lambda r:r["id"]):
        key = fingerprint(row["id"])
        if key not in unavailable:
            available.append(row["id"])
            unavailable.add(key)
    rng = np.random.default_rng(275122026)
    ids = rng.choice(available, min(len(available),150), replace=False)
    pools = {}
    for name, block in (("practice", ids[:100]), ("probe", ids[100:])):
        roles = (["right","left","right"] if name=="practice" else ["right","left"])
        candidates = []
        for i,j in enumerate(block):
            side = roles[i % len(roles)]
            c = dict(card(int(j), "full", i, 1), reply_seed=int(rng.integers(1,2**30)),
                     profile="reach", opening="random")
            while True:
                c["seed"] = int(rng.integers(1,2**30))
                if FAR.portfolio(c,0)[0]["sector"] == side:
                    break
            c["key"]=f"full-{i}-{c['seed']}"
            candidates.append(dict(card=c, side=side))
        pools[name]=candidates
    p=dict(pools=pools, target=LIMITS, source=_hash(SOURCE), bank=_hash(prior.previous.trial.inner.stock.weights(SOURCE)),
           law=_hash(Path(FAR.__file__)), feeds=_hash(FEEDS), prior=_hash(prior.PLAN),
           full=base["assessment"], cap_practice=6, cap_probe=2,
           question="Can a larger dose of actual lateral offers to the ordinary online learner establish reliable "
                    "wing-specific transfer? From the attained TT267 bank, prepare up to forty short chronological "
                    "practice points with verified first wings. The first eight independently qualified openings from "
                    "distinct held launches on each side form a diagnostic scored offer. The qualifying stationary "
                    "arm is never the learner; admission uses only a positively timed actual flight in the appointed "
                    "sector. Stop once each quota fills or the assigned candidates are exhausted. Never skip a "
                    "learner miss. Further legs in each point are ordinary independent raw TT263 draws. Freeze the "
                    "actual final bank on the twelve unchanged full-game TT268 streams and compare with the existing "
                    "same-source frozen scores there. Probe caps and training caps are measured by alternating "
                    "returns. All full held points use the ordinary 240 limit. Report omissions and missed placements.")
    if DESIGN.exists() and _read(DESIGN)!=p:
        raise ValueError("Design differs")
    _write(DESIGN,p)


def qualify():
    p=_read(DESIGN)
    shots=measured_launches(FEEDS)
    receipts, decks = {}, {}
    with centered(_read(SOURCE)["ready"]),closing(FAR.arena()) as arena:
        for deck,pool in p["pools"].items():
            accepted=Counter()
            recorded=[]
            cards=[]
            for proposed in pool:
                c,side=proposed["card"],proposed["side"]
                if accepted[side] >= LIMITS[deck][side]:
                    continue
                raw=commissioning.capture(arena,c,shots[c["id"]])
                first=raw["replies"][0] if raw["replies"] else {}
                supported=(first.get("legal_delivery",False) and first["actual_sector"]==side
                           and first["actual_physical_support"] is not None)
                recorded.append(dict(id=c["id"],side=side, attempt=first.get("selected"),legal=first.get("legal_delivery",False),
                                     actual=first.get("actual_sector"),supported=supported,
                                     events=raw["events_sha256"]))
                if supported:
                    cards.append(c)
                    accepted[side]+=1
                if all(accepted[s]>=n for s,n in LIMITS[deck].items()):
                    break
            receipts[deck]=recorded
            decks[deck]=cards
            print(deck,dict(accepted),len(recorded),flush=True)
    _write(PLAN,dict(practice=decks["practice"],probe=decks["probe"],assessment=p["full"],
                     preparation=receipts,design=_hash(DESIGN)))


def play(role):
    p=_read(PLAN)
    if p["design"]!=_hash(DESIGN) or _hash(SOURCE)!=_read(DESIGN)["source"]:
        raise ValueError("Changed qualification or starting policy")
    deck="practice" if role=="practice" else ("probe" if role.endswith("probe") else "assessment")
    if role in ("after-probe","after-full") and len(_read(OUT)["rows"])!=len(p["practice"]):
        raise ValueError("Missing earned endpoint")
    source = SOURCE if role in ("practice","before-probe") else OUT
    training=role=="practice"
    path=ROOT/f"{role}.json.gz"
    run_plan=PLAN
    if deck=="probe":
        run_plan=ROOT/"probe-plan.json"
        ds=dict(assessment=p["probe"],qualified=_hash(PLAN))
        if not run_plan.exists(): _write(run_plan,ds)
        if _read(run_plan)!=ds: raise ValueError("Probe changed")
    args=argparse.Namespace(n=len(p[deck]),mode="live" if training else "frozen",
                            deck="practice" if training else "assessment",feeds=FEEDS,
                            cap={"practice":6,"probe":2,"assessment":240}[deck],resume=path.exists())
    with patch.object(GAME,"full",FAR):
        GAME.evaluate(args,source,run_plan,path)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("seal","qualify","practice","before-probe","after-probe","after-full"))
    a=ap.parse_args()
    if a.stage=="seal":seal()
    elif a.stage=="qualify":qualify()
    else:play(a.stage)
