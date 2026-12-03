"""Factor the learned early reach and the earlier rewarded motor experience in physical games."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from unittest.mock import patch

import numpy as np

from . import tt453_paid_motion as paid
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

r=paid.reach
ROOT=r.ROOT


def acquired():
    cases=_read(ROOT/"practice-15627.json")["rows"]
    earlier=max(cases,key=r.rank)["params"]
    later=max(_read(ROOT/"paid-practice-15627.json")["rows"],key=r.rank)
    assert later["powered"]
    return np.array(earlier),later["feedback"]


def exam():
    f=ROOT/"transfer-plan.json"
    if f.exists():return _read(f)
    g=r.prior.G
    pool=r.L.h.old.base.low.pool
    raw=pool.measured_launches(g.FEEDS)
    _,_,seeds,deny,limits,_=pool.reference.candidate_pool()
    paths=set(g.manifests(before=453))
    for folder in ROOT.parent.glob("tt4[345][0-9]_*"):
        paths.update(folder.glob("*plan.json"));paths.update(folder.glob("**/protocol.json"))
    for path in paths:
        for v in g.fresh.records(_read(path)):
            i=v.get("id",v.get("release"))
            if isinstance(i,int):deny.add(i)
            seeds.update(v[k] for k in ("seed","reply_seed") if isinstance(v.get(k),int))
    for path in paid.SOURCES:
        deny.update(c["id"] for c in _read(path)["cards"])
    def fp(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    seen={fp(i) for i in deny if i in raw}
    ids=[]
    for i in sorted(pool.eligible(raw,deny,limits),key=lambda i:raw[i]["pos_x"]):
        if i%16 != 13 or fp(i) in seen:continue
        ids.append(i);seen.add(fp(i))
    rng=np.random.default_rng(453333)
    ids=[int(x) for chunk in np.array_split(ids,4) for x in rng.choice(chunk,4,replace=False)]
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(s);return s
    cards=[dict(pool.card(i,"full",j,seed()),opening="random",profile="reach",reply_seed=seed()) for j,i in enumerate(ids)]
    p=dict(assessment=cards,shots={str(i):pool.rotate(raw[i]) for i in ids},
           model=[_hash(ROOT/f) for f in ("practice-15627.json","paid-practice-15627.json")],
           allocation="Four fresh measured launch starts per signed original launch-position quartile; mixed TT381 opponent. "
                      "All drawn before any transfer game. Only camera and encoders can select the learned movement.")
    _write(f,p);return p


def key(x):
    return np.asarray(x)[[0,2,3,4,5]]/np.array([.18,.16,.88,1.4,1.35])


def anchor(row):
    return next(key(x) for _,x,*_ in row["tt386"]["sensor"] if x is not None and x[4]<-.9)


class Local:
    def __init__(self,fn,source,protected):
        self.fn,self.source,self.protected=fn,source,np.array(protected)
        self.chosen=None;self.active=0

    def __call__(self,params,x,q,ref,base,stride,lo,hi):
        if x is not None and x[4]>.8:
            self.chosen=None
        if x is not None and x[4]<-.9 and self.chosen is None:
            k=key(x);dist=np.linalg.norm(k-self.source)
            others=np.min(np.linalg.norm(self.protected-k,axis=1))
            self.chosen=bool(dist<1.85 and dist<others)
        if self.chosen:
            self.active+=1
            return self.fn(params,x,q,ref,base,stride,lo,hi)
        return base


def play(mode):
    data=_read(r.prior.ROOT/"development/entry.json.gz");idx={x["shot"]["id"]:x for x in data["rows"]}
    early,late=acquired()
    tree,cmd,groups=paid.corpus()
    deck=exam();factor=mode=="factor"
    if factor:
        cards=[c for c in data["cards"] if c["id"] in r.TRAIN]
    else:cards=deck["assessment"]
    path=ROOT/f"{mode}.json.gz";out=_read(path)["rows"] if path.exists() else []
    if len(out)==len(cards):return
    successes=[anchor(x) for x in data["rows"] if x["placements"]["delivered"][0]["near_landed"]]
    with (r.L.coach(r.L.draw,Counter()),r.L.h.old.base.native.driver.enabled(),r.MP.centered(data["ready"]),
          closing(r.L.OP.arena()) as arena):
        res=r.MP.resources(arena)
        with closing(res[0]):
            for c in cards[len(out):]:
                ident=c["id"]
                src=idx[ident] if factor else dict(shot=deck["shots"][str(ident)])
                if factor:
                    variants={}
                    random=np.random.default_rng(453999).permutation(len(cmd))
                    for name,parameters,label in (("base",np.zeros(5),None),("reach",early,None),
                             ("prior_only",np.zeros(5),cmd),("shuffled",early,cmd[random]),("combined",early,cmd)):
                        fn=paid.EARLY if label is None else paid.feedback(tree,label,groups,*late)
                        with patch.object(r,"action",fn):
                            variants[name]=r.point(arena,res,c,src,parameters,True)
                    original=variants["base"]
                    assert original["actions"]==digest_json(src["actions"])
                    assert all(z["opening"]==original["opening"] for z in variants.values())
                    result=dict(id=ident,variants=variants)
                else:
                    fn=Local(paid.feedback(tree,cmd,groups,*late),anchor(idx[15627]),successes)
                    if mode=="learned":
                        actor=fn
                    elif mode=="memory":
                        actor=paid.feedback(tree,cmd,groups,*late)
                        early=np.zeros(5)
                    else:
                        actor=lambda params,x,q,ref,base,stride,lo,hi:base
                    with patch.object(r,"action",actor):
                        result=r.point(arena,res,c,src,early,True)
                    result.update(id=ident,active_ticks=fn.active if mode=="learned" else None)
                    assert result["full_events"][-1]["kind"]=="point"
                out.append(result);_write(path,dict(rows=out))
                print(mode,ident,result.get("own"),flush=True)


if __name__=="__main__":
    p=ArgumentParser();p.add_argument("role",choices=("base","learned","factor","memory"))
    play(p.parse_args().role)
