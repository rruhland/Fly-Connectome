"""Rehearse comparable direct memories, then independently score naturally played whole streaks."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
from statistics import median

import numpy as np

from . import tt573_policy as motor, tt583_consistent as robust
from . import tt583_local_memory as memory
from .tt4_transfer_trial import _read, _write, _hash

C=memory.course;A=C.A;ROOT=C.ROOT
PLAN=ROOT/"whole-protocol.json";MODEL=ROOT/"memory-checkpoint.json"


def seal():
    if PLAN.exists():
        return _read(PLAN)
    exp=C.expanded.check()
    with patch.multiple(A.roster,ROOT=ROOT,SEED=5831611,NEW={"fresh":24}):
        decks,_=A.roster.fresh_decks()
    deck=decks["fresh"]
    source=C.check();learned={r["id"] for k in ("families","other_practice","unrelated") for r in source[k]}
    exams={c["id"] for c in deck["assessment"]}|set(deck["continuation_ids"])
    if exams & learned or learned & {c["id"] for c in exp["old"]}:
        raise ValueError("Fresh or retention overlap with intake")
    out=dict(deck=deck,old=exp["old"],old_origins=exp["old_origins"],method=_hash(Path(__file__)),acquisition=_hash(C.PLAN),
        question="Same matched number of practiced real situations; fit corroborated memory on nearby arrivals versus unrelated practice. "
        "The old incumbent is a third role. If neighborhood practice yields additional physically powered held returns versus "
        "stock in local cases, test for generalization on a full prospective roster. All roles' real win-carries continue.")
    _write(PLAN,out);return out


def fit():
    p=C.check()
    center=[memory.observed(c) for c in p["families"]]
    other=[memory.observed(c) for c in p["other_practice"]]
    near=[memory.observed(c,v["label"],i) for i,c in enumerate(p["families"]) for v in c["variants"] if v["label"].startswith("fit_")]
    models={}
    for name,rows in (("near",center+near),("unrelated",center+other)):
        models[name]=[dict(id=r["id"],x=r["x"].tolist(),y=r["y"].tolist()) for r in robust.train(rows)]
    _write(MODEL,dict(models=models,scale=_read(ROOT/"local-memory-results.json")["scale"],protocol=_hash(PLAN)))


class Player(motor.Player):
    def __init__(self,role,checkpoint):
        super().__init__(None if role=="stock" else {"active":True})
        if role!="stock":
            self.rows=[dict(id=r["id"],x=np.asarray(r["x"]),y=np.asarray(r["y"])) for r in checkpoint["models"][role]]
            self.scale=np.asarray(checkpoint["scale"])

    def select(self,cut):
        j=memory.decide(self.rows,memory.public_state(cut),self.scale)
        choice=C.MODES[j]
        return choice,[float(k==choice) for k in range(13)]


def path(stage,i,role):
    return ROOT / f"whole-{stage}-{i:02d}-{role}.json.gz"


def play(role,core,part,parts):
    p=_read(PLAN);ck=_read(MODEL)
    if ck["protocol"]!=_hash(PLAN) or p["method"]!=_hash(Path(__file__)):
        raise ValueError("Changed evaluation protocol")
    A.S.C.worker([core])
    for stage,n in (("fresh",24),("old",12)):
        for i in range(part,n,parts):
            if stage=="old" and role=="stock":
                continue
            if stage=="fresh":
                deck=p["deck"];index=i
            else:
                old=p["old"][i];deck=p["old_origins"][old["key"]];index=old["original_index"]
            dest=path(stage,i,role)
            z=_read(dest) if dest.exists() else dict(complete=False,points=[],returns=0,model=_hash(MODEL))
            if z["model"]!=_hash(MODEL):
                raise ValueError("Different tested checkpoint")
            while not z["complete"]:
                j=len(z["points"]);card,shot=A.S.match.serve(deck,index,j)
                one=C.game.episode(card,shot,j,z["returns"],Player(role,ck))
                z["points"].append(one)
                if one["reason"]=="timeout":
                    z["censored"]=True;_write(dest,z);raise ValueError("Unresolved point")
                z.update(complete=one["reason"]=="arm_fault",returns=one["closing_count"])
                A.S.match.verify_stream(z,deck,index)
                _write(dest,z)
            print(stage,i,role,z["returns"],flush=True)


def report():
    p=_read(PLAN);rows=[];summary={}
    for stage,n in (("fresh",24),("old",12)):
        totals={k:[] for k in ("stock","near","unrelated")}
        for i in range(n):
            r={}
            for k in totals:
                f=Path(p["old"][i]["baseline"]) if stage=="old" and k=="stock" else path(stage,i,k)
                z=_read(f)
                if not z["complete"]:
                    raise ValueError("Incomplete assessment")
                totals[k].append(z["returns"]);r[k]=dict(score=z["returns"],sha256=_hash(f))
            rows.append(dict(stage=stage,index=i,roles=r))
        summary[stage]={k:dict(n=len(v),total=sum(v),median=median(v),zeros=v.count(0),best=max(v)) for k,v in totals.items()}
    _write(ROOT/"whole-results.json",dict(summary=summary,rows=rows,protocol=_hash(PLAN),checkpoint=_hash(MODEL)))
    print(summary)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__);cli.add_argument("task",choices=("seal","fit","play","report"))
    cli.add_argument("--role",choices=("stock","near","unrelated"),default="stock")
    cli.add_argument("--core",type=int,default=0);cli.add_argument("--part",type=int,default=0);cli.add_argument("--parts",type=int,default=1)
    a=cli.parse_args()
    play(a.role,a.core,a.part,a.parts) if a.task=="play" else globals()[a.task]()
