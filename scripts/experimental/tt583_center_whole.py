"""Fresh-game comparison of the center-only direct memory that earned five held shot repairs."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from . import tt583_whole as whole
from .tt4_transfer_trial import _read, _write, _hash

PLAN=whole.ROOT/"center-whole-protocol.json"


def seal():
    if PLAN.exists():
        return _read(PLAN)
    q=whole.C.check()
    center=whole.robust.train([whole.memory.observed(c) for c in q["families"]])
    rows=[dict(id=r["id"],x=r["x"].tolist(),y=r["y"].tolist()) for r in center]
    model=dict(models={"center":rows},scale=_read(whole.ROOT/"local-memory-results.json")["scale"],
               original_protocol=_hash(whole.PLAN))
    out=dict(source=_hash(Path(__file__)),model=model,prior=_hash(whole.ROOT/"local-memory-results.json"),
        admission="Center-only was advanced after its realized wins on completed held motor cases. All original "
        "24 fresh launches and old12 remain unopened and unmodified. Neighborhood memory did not advance.")
    _write(PLAN,out)
    return out


def play(core,part,parts):
    exp=_read(whole.PLAN);q=_read(PLAN);ck=q["model"]
    if q["source"]!=_hash(Path(__file__)) or ck["original_protocol"]!=_hash(whole.PLAN):
        raise ValueError("Changed chosen model or prior-sealed full game deck")
    whole.A.S.C.worker([core])
    for stage,n in (("fresh",24),("old",12)):
        for i in range(part,n,parts):
            if stage=="fresh":
                d=exp["deck"];index=i;roles=("stock","center")
            else:
                c=exp["old"][i];d=exp["old_origins"][c["key"]];index=c["original_index"];roles=("center",)
            for role in roles:
                f=whole.path(stage,i,role)
                z=_read(f) if f.exists() else dict(complete=False,points=[],returns=0,model=_hash(PLAN))
                if z["model"]!=_hash(PLAN):
                    raise ValueError("Another actor supplied these data")
                while not z["complete"]:
                    j=len(z["points"]);card,shot=whole.A.S.match.serve(d,index,j)
                    p=whole.C.game.episode(card,shot,j,z["returns"],whole.Player(role,ck))
                    z["points"].append(p)
                    if p["reason"]=="timeout":
                        z["censored"]=True;_write(f,z);raise ValueError("Unresolved point retained")
                    z.update(complete=p["reason"]=="arm_fault",returns=p["closing_count"])
                    whole.A.S.match.verify_stream(z,d,index)
                    _write(f,z)
                print(stage,i,role,z["returns"],flush=True)


def report():
    p=_read(whole.PLAN);rows=[];summary={}
    for stage,n in (("fresh",24),("old",12)):
        scores={"center":[],"stock":[]}
        for i in range(n):
            r={}
            for role in scores:
                f=Path(p["old"][i]["baseline"]) if stage=="old" and role=="stock" else whole.path(stage,i,role)
                z=_read(f)
                if not z["complete"]:
                    raise ValueError("Incomplete full streak")
                if stage=="fresh":
                    whole.A.S.match.verify_stream(z,p["deck"],i)
                scores[role].append(z["returns"])
                r[role]=dict(score=z["returns"],sha256=_hash(f))
            rows.append(dict(stage=stage,index=i,roles=r))
        summary[stage]={k:dict(total=sum(v),median=median(v),zeros=v.count(0),best=max(v)) for k,v in scores.items()}
    _write(whole.ROOT/"center-whole-results.json",dict(summary=summary,rows=rows,protocol=_hash(PLAN)))
    print(summary)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__);cli.add_argument("stage",choices=("seal","play","report"))
    cli.add_argument("--core",type=int,default=0);cli.add_argument("--part",type=int,default=0);cli.add_argument("--parts",type=int,default=3)
    a=cli.parse_args()
    play(a.core,a.part,a.parts) if a.stage=="play" else globals()[a.stage]()
