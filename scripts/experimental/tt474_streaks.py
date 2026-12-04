"""Run the final shared arm and its incumbent through complete, preassigned arm-fault streaks."""
from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from unittest.mock import patch

from . import tt462_streak_match as match
from . import tt474_carried_rally_course as course
from .tt4_transfer_trial import _hash,_read,_write

ROOT=course.ROOT/"streaks"
PLAN=ROOT/"protocol.json"


def seal():
    if PLAN.exists():return _read(PLAN)
    ROOT.mkdir(exist_ok=True)
    p=course.seal()
    cards=p["course"]+p["transfer"]
    pool=set(match.seal()["continuation_ids"])
    for folder in course.ROOT.parent.glob("tt4[6-7][0-9]_*"):
        for f in folder.rglob("protocol.json"):
            for row in course.M.G.fresh.records(_read(f)):
                pool.discard(row.get("id",row.get("release")))
    if len(pool)<100:raise ValueError("Insufficient original measured continuation serves")
    plan=dict(assessment=cards,shots=p["shots"],continuation_ids=sorted(pool),seed=47498173,
              course=_hash(course.PLAN),law=_hash(Path(course.opponent.__file__)),
              protocol="Each ordinary new serve is preassigned by stream and ordinal, independent of arm and score. "
              "Run both policies from the same measured start, carrying the count on a won point, let or absent feed. "
              "Stop a stream only on its first genuine playable arm loss. First eight starts are practice; "
              "the separate twelve are withheld from motor practice and previously played by the incumbent.")
    _write(PLAN,plan)
    return plan


def native_point(card,shot,opening,book):
    field=course.Field(book)
    M=course.M
    base=M.Actor
    class Direct(base):
        def __init__(self,weights,incumbent_field):
            super().__init__(weights,None if incumbent_field is None else field)
    world=M.WORLD[0]
    exchange=world[0].exchange
    def observe(*args,**kwargs):
        z=exchange(*args,**kwargs)
        field.notice(z[-1]["events"])
        return z
    with patch.object(M,"Actor",Direct),patch.object(world[0],"exchange",observe),course.opponent.enabled([]):
        return match.play_one(world,card,shot,"carried",opening)


def stream(job):
    role,index,model_pin,book=job
    plan=_read(PLAN)
    f=ROOT/role/f"{index:02d}.json.gz"
    out=_read(f) if f.exists() else dict(model=model_pin,plan=_hash(PLAN),points=[])
    if out["model"]!=model_pin or out["plan"]!=_hash(PLAN):
        raise ValueError("Changed frozen policy or schedule on resume")
    score=0
    for j,p in enumerate(out["points"]):
        card,shot=match.serve(plan,index,j)
        counter=match.PointCounter(score)
        counter.observe(p["events"])
        expected=counter.finish()
        if p["card"]!=card or p["shot"]!=shot or any(p[k]!=v for k,v in expected.items()):
            raise ValueError("Invalid saved referee sequence")
        if p["reason"]=="arm_fault" and j!=len(out["points"])-1:
            raise ValueError("New serve after arm loss")
        score=p["closing_count"]
    while not out["points"] or out["points"][-1]["reason"]!="arm_fault":
        n=len(out["points"])
        c,s=match.serve(plan,index,n)
        p=native_point(c,s,score,book)
        score=p["closing_count"]
        out["points"].append(p)
        _write(f,out)
    return dict(index=index,id=out["points"][0]["card"]["id"],returns=score,
                longest_ordinary_point=max(len(p["counted_times"]) for p in out["points"]),
                serves=len(out["points"]),won=sum(p["reason"]=="opponent_miss" for p in out["points"]))


def run(role,cores):
    p=seal()
    (ROOT/role).mkdir(exist_ok=True)
    book=[]
    pin=_hash(course.motor_skill.lesson.MODEL)
    if role=="learned":
        final=course.checkpoint(course.WAVES-1)
        completed=_read(final)
        if len(completed["rows"])!=len(course.seal()["course"]):
            raise ValueError("Final shared checkpoint is still training")
        book=completed["book"]
        pin=_hash(final)
    jobs=[(role,i,pin,book) for i in range(len(p["assessment"]))]
    with get_context("spawn").Pool(len(cores),initializer=course.M.worker,initargs=(cores,)) as workers:
        rows=list(workers.imap(stream,jobs))
    cut=len(course.seal()["course"])
    result={}
    for name,group in (("practiced",rows[:cut]),("held",rows[cut:])):
        nums=[r["returns"] for r in group]
        result[name]=dict(rows=group,total=sum(nums),median=median(nums),maximum=max(nums),zeros=nums.count(0),
                          longest_ordinary_point=max(r["longest_ordinary_point"] for r in group))
    _write(ROOT/f"{role}.json",result)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=("seal","base","learned"))
    parser.add_argument("--cores",nargs="+",type=int,default=[4])
    a=parser.parse_args()
    if a.role=="seal":seal()
    else:run(a.role,a.cores)
