"""Measure point-length retention, playable-opening failures and awarded winners."""
from statistics import median

from . import tt458_earned_policy as course
from .tt4_transfer_trial import _read, _write


def summarize(rows):
    out={}
    for role in ("before","after"):
        grades=[q[role]["grade"] for q in rows]
        offered=[g for g in grades if g["opening"] is not None]
        scores=[g["own"] for g in grades]
        out[role]=dict(points=len(rows),offers=len(offered),opening_faults=sum(g["opening"]==0 for g in offered),
                       absent=len(rows)-len(offered),own=sum(scores),median=median(scores),max=max(scores),
                       median_playable=median(g["own"] for g in offered) if offered else None,
                       five=sum(v>=5 for v in scores),wins_by_return=sum(g["won_on_return"] for g in grades),
                       powered=sum(g["powered"] for g in grades))
    out["longer"]=sum(q["after"]["grade"]["own"]>q["before"]["grade"]["own"] for q in rows)
    out["shorter"]=sum(q["after"]["grade"]["own"]<q["before"]["grade"]["own"] for q in rows)
    out["identical_commands"]=sum(q["after"]["actions"]==q["before"]["actions"] for q in rows)
    return out


def report():
    results={}
    for stage,n in (("rehearsal",52),("old",24),("fresh",24)):
        r=_read(course.ROOT/f"{stage}-games.json.gz")["rows"]
        if len(r)!=n:raise ValueError("Incomplete recruitment")
        results[stage]=summarize(r)
        for width in sorted({q["width"] for q in r}):
            results[f"{stage}-{width}"]=summarize([q for q in r if q["width"]==width])
    _write(course.ROOT/"results.json",results)
    print({k:v for k,v in results.items() if "-" not in k})


if __name__=="__main__":
    report()
