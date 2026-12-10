"""Post-course comparison to unchanged TT553 on the same 24 online assignments."""
from argparse import ArgumentParser
from statistics import median

from . import tt571_consolidation as course, tt571_public_online as public
from .tt4_transfer_trial import _read, _hash, _write
from .tt_rally_credit import rally_outcomes


def path(i):
    return course.ROOT/f"online-reference-tt553-{i:02d}.json.gz"


def play(core, part, parts):
    deck=course.A.check()["deck"]["online"]
    course.A.S.C.worker([core])
    for i in range(part,len(deck["assessment"]),parts):
        f=path(i)
        z=_read(f) if f.exists() else dict(protocol=_hash(course.A.PLAN),points=[],complete=False,returns=0)
        if z["protocol"]!=_hash(course.A.PLAN):
            raise ValueError("Different preassigned online deck")
        course.A.S.match.verify_stream(z,deck,i)
        while not z["complete"] and not z.get("censored"):
            j=len(z["points"])
            c,shot=course.A.S.match.serve(deck,i,j)
            point=course.episode(c,shot,j,z["returns"],course.Policy(None))
            if point["windows"] or point["changed"]:
                raise ValueError("Reference learner was altered")
            z["points"].append(point)
            if point["reason"]=="timeout":
                z["censored"]=True
            else:
                z.update(returns=point["closing_count"],complete=point["reason"]=="arm_fault")
                course.A.S.match.verify_stream(z,deck,i)
            _write(f,z)
        print(i,z["returns"],flush=True)


def report():
    deck=course.A.check()["deck"]["online"]
    rows=[]
    for i,c in enumerate(deck["assessment"]):
        files={"tt553":path(i),"carried":public.file("carried",i),"reset":public.file("reset",i),"frozen":public.file("frozen",i)}
        roles={}
        for role,f in files.items():
            z=_read(f)
            if not z["complete"]:
                raise ValueError("Incomplete or censored reference course")
            course.A.S.match.verify_stream(z,deck,i)
            events=[a for q in z["points"] for a in rally_outcomes(q["events"])]
            if sum(a["legal"] for a in events)!=z["returns"]:
                raise ValueError("Legal count mismatch")
            roles[role]=dict(score=z["returns"],answered=sum(a["powered"] for a in events),sha256=_hash(f))
        rows.append(dict(index=i,id=c["id"],width=c["exposure"],roles=roles))
    out={}
    for role in files:
        scores=[r["roles"][role]["score"] for r in rows]
        out[role]=dict(total=sum(scores),median=median(scores),zeros=scores.count(0),ge5=sum(x>=5 for x in scores),
                       best=max(scores),answered=sum(r["roles"][role]["answered"] for r in rows))
    _write(course.ROOT/"online-retained-reference.json",dict(assignment_sha256=_hash(course.A.PLAN),rows=rows,summary=out,
           timing="Added the previously frozen TT553 comparator after observing the three originally assigned learners. All original starting and continuation cards retained."))
    print(out)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("play","report"))
    cli.add_argument("--core",type=int,default=2)
    cli.add_argument("--part",type=int,default=0)
    cli.add_argument("--parts",type=int,default=2)
    args=cli.parse_args()
    play(args.core,args.part,args.parts) if args.stage=="play" else report()
