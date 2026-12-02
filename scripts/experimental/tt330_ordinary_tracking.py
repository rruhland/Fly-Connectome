"""Compare tracking-only preparation on the same unseen ordinary TT328 starts."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import tt330_tracking_preparation as simple, tt328_continuous_feedback as full
from . import tt314_low_course as score
from .tt4_transfer_trial import _hash, _read, _write

ROOT=simple.ROOT/"ordinary"
PLAN=ROOT/"protocol.json"


def seal():
    p=full.checked()
    simple.seal()
    pins=[simple.PLAN,simple.ROOT/"results.json",full.PLAN,Path(full.__file__),Path(simple.__file__)]
    experimental=dict(parent_plan_sha256=_hash(full.PLAN),inputs={str(f):_hash(f) for f in pins},
                      assessment=p["assessment"],scope="Additional prespecified interpretation of TT328: same sixteen "
                      "unfiltered assignments, public own-score rearming, geometry-only preparation without any "
                      "learned hitting effects, ordinary stock unchanged. Compare end-to-end against stock and "
                      "the independently selected full learned-effect arm. No exclusion for missed serves or controls.")
    if PLAN.exists() and experimental!=_read(PLAN):
        raise ValueError("Frozen comparison changed")
    if not PLAN.exists():
        ROOT.mkdir(parents=True,exist_ok=True)
        _write(PLAN,experimental)
    return p


def play():
    seal()
    def participant(*args):
        return full.EpisodeParticipant(*args,controller=simple.Tracking)
    full.run("feedback",plan=full.PLAN,folder=ROOT,participant=participant)


def report():
    p=seal()
    arms={"stock":full.finished("stock"),"conditional":full.finished("feedback"),
          "tracking":full.finished("feedback",plan=full.PLAN,folder=ROOT)}
    groups={}
    for name,doc in arms.items():
        values=[r["score"]["learner"] for r in doc["rows"]]
        games=[]
        for c,r in zip(p["assessment"],doc["rows"],strict=True):
            offers=r["placements"]["delivered"]
            missing=[]
            req=r["placements"]["requested"]
            for j,q in enumerate(req):
                if any(o["leg"]==q["leg"] for o in offers): continue
                end=req[j+1]["time_s"] if j+1<len(req) else float("inf")
                fed=any(e["kind"]=="legal_return" and e["side"]==1 and q["time_s"]<=e["time"]<end for e in r["events"])
                missing.append(dict(leg=q["leg"],far_failed_legal_feed=fed))
            games.append(dict(id=c["id"],own=r["score"]["learner"],far=r["score"]["opponent"],
                              opening=bool(offers and offers[0]["leg"]==0 and offers[0]["near_landed"]),
                              failed_requests=missing,terminal=next((e for e in reversed(r["events"])
                              if e["kind"] in ("point","timeout","let")),None)))
        groups[name]=dict(own=sum(values),far=sum(q["far"] for q in games),median=float(np.median(values)),
                          survival={str(k):sum(n>=k for n in values) for k in (1,5,15,30,100)},games=games)
    pairs={a+"__"+b:score.pair(arms[a],arms[b]) for a,b in
           (("stock","conditional"),("stock","tracking"),("conditional","tracking"))}
    _write(ROOT/"results.json",dict(assignment=_hash(PLAN),groups=groups,pairs=pairs))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal","play","report"))
    stage=parser.parse_args().stage
    if stage=="seal":seal()
    elif stage=="play":play()
    else:report()
