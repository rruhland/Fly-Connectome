"""Evaluate the completed no-new-faults policy on all twelve original retained starts."""
from argparse import ArgumentParser
from statistics import median

from . import tt597_shared_live_feedback as shared
from .tt4_transfer_trial import _read, _write

T=shared.course


def dest(i):
    return shared.ROOT/f"old-{i:02d}-no-faults.json.gz"


def evaluate(core, shard, parts):
    protocol=T.check()
    end=_read(shared.ROOT/f"no_faults-{T.N}-summary.json")
    book=shared.NoNewFaults(_read(T.BANK))
    for i in range(T.N):
        stream=_read(shared.ROOT/f"no_faults-{i:03}.json.gz")
        for p in stream["points"]:
            for e in p["feedback"]:
                book.ingest(e)
    if book.stamp()!=end["end"]:
        raise ValueError("Terminal trained model cannot be restored exactly")
    book.updates=False
    T.F.S.C.worker([core])
    for i in range(shard,len(protocol["old"]),parts):
        if dest(i).exists():
            if _read(dest(i))["frozen_model"]!=end["end"]:
                raise ValueError("Earlier assessment used a different learned model")
            continue
        d,k=T.context(protocol,"older",i)
        tickets=T.tickets(protocol,i,"carry","older")
        # Only another frozen, matched entrant's native record from the same old stream can qualify.
        donors=[_read(T.destination("older",i,r)) for r in ("carry","frozen")]
        count=ordinal=0
        points=[];borrowed=[]
        while True:
            j=len(points)
            card,shot=T.F.S.match.serve(d,k,j)
            q=None;donor=None
            for r in donors:
                if j<len(r["points"]):
                    q=shared.shadow(r["points"][j],card,shot,j,count,ordinal,tickets,book)
                    if q is not None:
                        donor=r["role"];break
            if q is None:
                q=T.F.point(card,shot,j,count,book,ordinal,tickets)
            if q["reason"]=="timeout" or book.stamp()!=end["end"]:
                raise ValueError("Unresolved old game or changing frozen control")
            T.audit_labels(q)
            points.append(q);borrowed.append(donor)
            count,ordinal=q["closing_count"],q["next_index"]
            if q["reason"]=="arm_fault":
                break
        _write(dest(i),dict(i=i,score=count,points=points,donors=borrowed,frozen_model=end["end"]))
        print("old no faults",i,count,flush=True)


def report():
    a=[_read(dest(i))["score"] for i in range(12)]
    s=_read(T.REPORT)["old"]
    r=dict(scores=a,total=sum(a),median=median(a),zeros=a.count(0),
           earlier={k:{"scores":v["scores"],"total":v["total"],"median":v["median"],"zeros":v["zero"]}
                    for k,v in s.items()})
    _write(shared.ROOT/"older-comparison.json",r)
    print(r,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("run","report"))
    cli.add_argument("--core",type=int,default=2)
    cli.add_argument("--shard",type=int,default=0)
    cli.add_argument("--parts",type=int,default=1)
    a=cli.parse_args()
    evaluate(a.core,a.shard,a.parts) if a.mode=="run" else report()
