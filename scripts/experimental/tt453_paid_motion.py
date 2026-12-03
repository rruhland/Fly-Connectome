"""Complete a newly learned reach using late joint commands from earlier answered strokes."""
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt453_early_reach as reach
from .tt4_transfer_trial import _read, _write
from .tt19_view_full_game import digest_json

SOURCES=[Path("artifacts/tt449_advantage_field/development/entry.json.gz"),
         Path("artifacts/tt406_wide_handoff/practice-teach.json.gz")]
SCALE=np.array([.14,.18,.12,1.,1.6,1.5,.55,.55,.55,.65,.65,.65,.65,.75])
EARLY=reach.action


def state(x,q,blade):
    return np.r_[x[:3]-blade[:3],x[3:],blade[3:],q[:5]]/SCALE


def corpus():
    keys,actions,refs=[],[],[]
    for path in SOURCES:
        for r in _read(path)["rows"]:
            ident=r["shot"]["id"]
            if ident in reach.TRAIN:continue
            sensed=reach.prior.sensor(r)
            poses=reach.optical.mapper().predict([v[2] for v in sensed])
            scores=[e for e in r["events"] if e["kind"]=="legal_return"]
            for a,b,c in zip(scores,scores[1:],scores[2:]):
                if [e["side"] for e in (a,b,c)] != [-1,1,-1]:continue
                first=max(0,int(np.ceil(a["time"]*60)))
                stop=min(len(sensed),int(b["time"]*60))
                for i in range(first,stop):
                    _,x,q,ref,*_=sensed[i]
                    if x is None or x[4]>=-.6:continue
                    if np.linalg.norm(x[:3]-poses[i,:3])>.60:continue
                    keys.append(state(np.asarray(x),q,poses[i]))
                    actions.append(r["actions"][i][:5])
                    refs.append(ident)
    return cKDTree(keys),np.asarray(actions),np.asarray(refs)


def feedback(tree,actions,groups,radius,authority,which):
    def act(params,x,q,ref,base,stride,lo,hi):
        original=EARLY(params,x,q,ref,base,stride,lo,hi)
        if x is None or x[4]>=-.6:return original
        blade=reach.optical.mapper().predict(q)[0]
        distance=np.linalg.norm(x[:3]-blade[:3])
        blend=np.clip((radius-distance)/.12,0,1)*authority
        if not blend:return original
        dist,idx=tree.query(state(x,q,blade),k=min(60,len(actions)))
        # Select a distinct paid source. Recompute from the new cue each clock.
        seen={}
        for d,i in zip(dist,idx,strict=True):
            if groups[i] not in seen:
                seen[groups[i]]=i
                if len(seen)>which:break
        target=actions[list(seen.values())[-1]]
        cmd=original.copy()
        cmd[:5]=(1-blend)*cmd[:5]+blend*target
        return np.clip((np.clip(ref+np.clip(cmd,-.8,.8)*stride,lo,hi)-ref)/stride,-.8,.8)
    return act


def run(release):
    data=_read(reach.prior.ROOT/"development/entry.json.gz")
    card,src=next((c,r) for c,r in zip(data["cards"],data["rows"],strict=True) if c["id"]==release)
    practice=_read(reach.ROOT/f"practice-{release}.json")["rows"]
    if len(practice)!=31:raise ValueError("Incomplete early reach experience")
    picked=max(practice,key=reach.rank)
    params=np.array(picked["params"])
    tree,actions,groups=corpus()
    config=[(r,g,k) for r in (.25,.42) for g in (.6,1.) for k in range(3)]
    path=reach.ROOT/f"paid-practice-{release}.json"
    out=_read(path)["rows"] if path.exists() else []
    with (reach.L.coach(reach.L.draw,Counter()),reach.L.h.old.base.native.driver.enabled(),
          reach.MP.centered(data["ready"]),closing(reach.L.OP.arena()) as arena):
        res=reach.MP.resources(arena)
        with closing(res[0]):
            for i,(radius,gain,rank) in enumerate(config):
                if i<len(out):continue
                with patch.object(reach,"action",feedback(tree,actions,groups,radius,gain,rank)):
                    row=reach.point(arena,res,card,src,params)
                if row["opening"]!=picked["opening"]:raise ValueError("Different incoming ball during practice")
                row["feedback"]=[radius,gain,rank]
                out.append(row)
                _write(path,dict(examples=len(actions),prior_releases=sorted(set(groups.tolist())),rows=out))
                print(release,i,row["near_touch_audit"],row["landed"],row["powered"],flush=True)
            if any(v["powered"] for v in out):
                best=max(out,key=reach.rank)
                with patch.object(reach,"action",feedback(tree,actions,groups,*best["feedback"])):
                    replay=reach.point(arena,res,card,src,params,full=True)
                assert replay["powered"] and replay["opening"]==picked["opening"]
                _write(reach.ROOT/f"paid-acquired-{release}.json.gz",replay)


if __name__=="__main__":
    from argparse import ArgumentParser
    parser=ArgumentParser()
    parser.add_argument("release",type=int,choices=reach.TRAIN)
    run(parser.parse_args().release)
