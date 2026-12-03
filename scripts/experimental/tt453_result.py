"""Summarize the full broad cohort and native matched openings."""
from statistics import median

from . import tt453_transfer as work
from .tt4_transfer_trial import _read,_write


def report():
    roles={}
    for role in ("base","learned","memory"):
        rows=_read(work.ROOT/f"{role}.json.gz")["rows"]
        if [r["id"] for r in rows]!=[c["id"] for c in work.exam()["assessment"]]:
            raise ValueError("Assessment is incomplete or out of order")
        scores=[r["own"] for r in rows]
        roles[role]=dict(legal=sum(scores),median=median(scores),zero=scores.count(0),
                         far=sum(r["far"] for r in rows),opening_legal=sum(r["landed"] for r in rows),
                         powered=sum(sum(bool(o["near_landed"]) for o in r["placements"]["delivered"][:-1]) for r in rows))
    base=_read(work.ROOT/"base.json.gz")["rows"]
    matched={}
    for role in ("learned","memory"):
        rows=_read(work.ROOT/f"{role}.json.gz")["rows"]
        matched[role]=[dict(id=x["id"],exact=bool(x["opening"] and x["opening"]==y["opening"]),
                            legal=[x["landed"],y["landed"]],powered=[x["powered"],y["powered"]],
                            scores=[x["own"],y["own"]]) for x,y in zip(base,rows,strict=True)]
    _write(work.ROOT/"summary.json",dict(roles=roles,openings=matched))
    print(roles)


if __name__=="__main__":
    report()
