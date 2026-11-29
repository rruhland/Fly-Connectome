"""Score all completed normal games and separate exact incoming rescue evidence."""

from collections import Counter
from pathlib import Path

from .tt126_reversal_io import ROOT, _hash, _read, _write


def close(x,y):
    if isinstance(x,dict):return isinstance(y,dict) and x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):return isinstance(y,list) and len(x)==len(y) and all(close(a,b) for a,b in zip(x,y,strict=True))
    if isinstance(x,float) and isinstance(y,(float,int)):return abs(x-y)<=1e-8
    return x==y


def report():
    path=ROOT/"games.json.gz";d=_read(path)
    pretraining=Path("artifacts/tt107_continued_interception/protocol.json")
    known=set(_read(pretraining)["training_releases"])
    games=[];matched=Counter();effects=[]
    for q in d["rows"]:
        c=q["card"]; a=q["arms"]["standard"];b=q["arms"]["early"]
        x,y=(r["placements"]["delivered"] for r in (a,b))
        first=next((t for t,(u,v) in enumerate(zip(a["actions"],b["actions"])) if u!=v),None)
        s=dict(id=c["id"],known_prior_release=c["id"] in known, scores=[a["score"]["learner"],b["score"]["learner"]],
               first_changed_command=first, active_readout_ticks=b["early_exposures"],
               detected=len(b["early_intervals"]),matched_offers=[])
        for i,(u,v) in enumerate(zip(x,y)):
            if not all(close(u[k],v[k]) for k in ("far_contact","near_bounce")):continue
            label=f"{int(u['near_landed'])}_to_{int(v['near_landed'])}"
            matched[label]+=1;s["matched_offers"].append([i,label])
            if u["near_landed"]!=v["near_landed"]:
                effects.append(dict(id=c["id"],known_prior_release=c["id"] in known,index=len(games),leg=i,kind=label))
        games.append(s)
    novel=[r for r in games if not r["known_prior_release"]]
    totals=lambda v:[sum(r["scores"][i] for r in v) for i in (0,1)]
    out=dict(source=_hash(path),complete=d["complete"],games=games,score_total=totals(games),
             score_max=[max((r["scores"][i] for r in games),default=0) for i in (0,1)],
             paired=dict(matched),effects=effects,novel_release_count=len(novel),novel_release_totals=totals(novel),
             inherited_training_catalog=_hash(pretraining))
    _write(ROOT/"game-summary.json",out);print(out,flush=True)


if __name__=="__main__":report()
