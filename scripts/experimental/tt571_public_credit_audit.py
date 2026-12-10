"""Reconstruct every online model update from the scoreboard and public motor windows alone."""
import argparse
from collections import Counter

from . import tt571_online as online, tt571_public_online as public
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json


def evidence(credits, reason, terminal_time, windows):
    """Settle only within one point. No ball event, geometry, or physical offer argument."""
    marks=[(t,1.) for t in credits]
    if reason=="arm_fault":
        marks.append((terminal_time,0.))
    elif reason=="timeout":
        return [],0
    records=[]
    ambiguous=0
    previous=-1.e-6
    for i,(when,won) in enumerate(marks):
        selected=[window for window in windows if previous < window["t"]/60. <= when+1e-9]
        if len(selected)==1:
            row=selected[0]
            following=marks[i+1][1] if i+1<len(marks) else None
            value=won if following is None else won+online.C.REV*following
            records.append(dict(t=row["t"],mode=row["mode"],feature=row["feature"],legal=won,following=following,target=value))
        elif len(selected)>1:
            ambiguous+=len(selected)
        previous=when
    return records,ambiguous


def grade(count):
    online.check()
    model=_read(online.C.MODEL)["groups"]["balanced"]
    rows=[]
    for role in online.ROLES:
        carry=online.Experience(model).dump()
        for i in range(count):
            path=public.file(role,i)
            tape=_read(path)
            if tape["protocol"]!=_hash(public.PLAN) or not tape["complete"]:
                raise ValueError("Missing completed streak")
            initial=carry if role=="carried" else online.Experience(model).dump()
            if initial!=tape["start"]:
                raise ValueError("Unexpected pre-streak state")
            replay=online.Experience(model,initial)
            labels=0
            endings=Counter()
            for p in tape["points"]:
                actual=p["score_feedback"]
                observed,amb=evidence(p["counted_times"],p["reason"],p["terminal"]["time"],p["windows"])
                if len(actual)!=len(observed) or amb!=p["ambiguous"]:
                    raise ValueError("Different public reward ownership")
                for a,b in zip(actual,observed,strict=True):
                    if any(a[k]!=v for k,v in b.items()):
                        raise ValueError(f"Different public update on {role}/{i}/{b['t']}")
                if role!="frozen":
                    replay.update(observed)
                labels+=len(observed)
                endings[p["reason"]]+=1
            end=replay.dump()
            if end!=tape["current"]:
                raise ValueError("Model history differs under scoreboard-only updates")
            if role=="carried":
                carry=end
            rows.append(dict(role=role,index=i,score=tape["returns"],verified_updates=labels,
                             endings=endings,ending_model=digest_json(end),tape_sha256=_hash(path)))
    stats={r:dict(streaks=count,labels=sum(row["verified_updates"] for row in rows if row["role"]==r)) for r in online.ROLES}
    if count==24:
        carried=[r["score"] for r in rows if r["role"]=="carried"]
        reset=[r["score"] for r in rows if r["role"]=="reset"]
        gains=[a-b for a,b in zip(carried,reset,strict=True)]
        i=max(range(count),key=gains.__getitem__)
        c,r=[_read(public.file(role,i)) for role in ("carried","reset")]
        ca,ra=[t["points"][0] for t in (c,r)]
        t=next(j for j,(x,y) in enumerate(zip(ca["actions"],ra["actions"])) if x!=y)
        a,b=[next(w for w in point["windows"] if w["t"]==t) for point in (ca,ra)]
        if (a["feature"]!=b["feature"] or a["explore"] or b["explore"] or a["mode"]==b["mode"]
              or a["balanced_prior"]!=b["balanced_prior"] or ca["card"]!=ra["card"]):
            raise ValueError("Cannot attribute the largest gain to a changed learned decision on the same observed input")
        paired=dict(longer=sum(x>0 for x in gains),equal=gains.count(0),shorter=sum(x<0 for x in gains),
                    strongest=dict(index=i,release=ca["card"]["id"],scores=[c["returns"],r["returns"]],
                        prior_settled_updates=[c["start"]["used"],r["start"]["used"]],first_different_command=t,
                        common_action_prefix_sha256=digest_json(ca["actions"][:t]),public_feature=a["feature"],
                        modes=[a["mode"],b["mode"]],exploration=[a["explore"],b["explore"]]))
        _write(online.ROOT/"public-credit-independent.json",dict(protocol_sha256=_hash(public.PLAN),
               rows=rows,stats=stats,paired=paired,strict_inputs=["within-point own legal award timestamps","public point outcome and time","optical action windows and actually chosen motors"]))
    print(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count",type=int,default=24)
    grade(p.parse_args().count)
