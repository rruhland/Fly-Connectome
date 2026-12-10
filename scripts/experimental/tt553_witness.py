"""Independent signed replay of important physical preference and any fresh learner changes."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os

from . import tt553_relative_practice as R, tt553_live as L, tt462_streak_witness as W
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt37_opponent_audit import guarded, verify_clearance

OUT=R.ROOT/"signed-physical-witness.json"


def run(core,fresh_only=False):
    os.sched_setaffinity(0,{core})
    P=R.seal();S=R.S;course=_read(R.RESULT);ready=_read(S.C.NEAR.source.PLAN)["ready"]
    work=[]
    def add(stage,entry,opts,role_entry):
        for k,f in opts:
            a=role_entry(k,f)
            work.append(dict(stage=stage,id=entry["id"],leg=entry.get("leg",0),
                role=k,source=str(f),source_sha256=_hash(f),point=a))
    for label,target,role in (("new_current",1.,"half"),("new_following",.35,"half"),("lost_following",-.35,"half")):
        q=next((x for x in course["rows"] if x['value'][role]==target),None)
        if q is None:continue
        c=next(r for r in P["assignments"] if r["id"]==q["id"])
        add(label,c,[("stock",Path(c["source"])),(role,R.role_path(c,role))],
            lambda tag,f:_read(f)["points"][0] if tag=="stock" else _read(f))
    from . import tt553_direct_development as D
    if D.OUT.exists():
        dp=_read(D.OUT)
        for tag, select in (("direct_development_new_current",lambda r:r["compared"]==1),
                            ("direct_development_new_following",lambda r:r["compared"]==.35),
                            ("direct_development_loss",lambda r:r["compared"]<0)):
            q=next((r for r in dp["rows"] if r["compared"] is not None and select(r)),None)
            if q is None:continue
            c=next(r for r in P["assignments"] if r["id"]==q["id"])
            add(tag,c,[("stock",Path(c["source"])),("learned",D.course_path(c["index"]))],
                lambda role,f:_read(f)["points"][0] if role=="stock" else _read(f))
    if L.RESULT.exists():
        F=_read(L.RESULT)
        for case in ([False,True],[True,False]):
            q=next((r for r in F["rows"] if (z:=r["registered_paired"]["first_playable"])
                    and z['exact_signed_prefix'] and z['legal']==case),None)
            if q is None:continue
            j=q["registered_paired"]["first_playable"]["point"]
            add("new_learner" if case[1] else "old_learner_lost",q,
                [(role,L.dest(q["index"],role))for role in ("stock","learned")],
                lambda _,f:_read(f)["points"][j])
        best=max(F["rows"],key=lambda q:q['learned']-q['stocks'])
        if best['learned']>best['stocks']:
            for role in ("stock","learned"):
                i=best["index"];f=L.dest(i,role)
                for j,point in enumerate(_read(f)["points"]):
                    work.append(dict(stage="whole_point_gain",id=best['id'],leg=0,role=role,
                                     point_index=j,source=str(f),source_sha256=_hash(f),point=point))
    if fresh_only:
        known=_read(OUT)
        if known['protocol_sha256']!=_hash(R.PLAN):raise ValueError("Changed early witness archive")
        results=[z for z in known["results"] if z["stage"]not in ("whole_point_gain","new_learner","old_learner_lost")]
        work=[z for z in work if z["stage"]in ("whole_point_gain","new_learner","old_learner_lost")]
    else:results=[]
    cache={}
    with (S.C.speed.fast_court(),W.court(ready) as (a,C),S.C.NEAR.local.partner.enabled([]),
          patch.object(S.M.C.core,"draw",S.C.plan.DRAW)):
        for w in work:
            cache_key=(w['source_sha256'],w['leg'],w.get('point_index',0))
            row=w.pop("point")
            if cache_key in cache:
                results.append(dict(**w,**cache[cache_key],identical_tape_reused=True));continue
            card,shot=row["card"],row["shot"];cpu=process_time()
            a.launch(shot,card=card);a.partner.reset(seed=card["seed"]);guarded(a,C)
            for j,u in enumerate(row["actions"]):
                _,_,done,capped,_=a.exchange(u,S.MP.FAR_COMMAND)
                if (done or capped) and j+1<len(row["actions"]):raise ValueError("Unrecorded terminal during signed control prefix")
            es=a.events;placements=a.point_placements()
            if any(digest_json(z)!=digest_json(row[k])for k,z in (("events",es),("placements",placements))):
                raise ValueError(f"Native signed replay differs {w['id']} {w['role']}")
            verify_clearance(a)
            actual=R.pair_result(dict(events=es,placements=placements),w["leg"])
            if actual is None and w["stage"]!="whole_point_gain":raise ValueError("A supposed gain had no real playable receipt")
            proof=dict(measured=actual,controls=len(row["actions"]),
                point_complete=bool(done),native_verified=True,signed_digest=digest_json(row["actions"]),
                physical_s=float(a.data.time),cpu_s=process_time()-cpu,CAD=a.clearance_result())
            cache[cache_key]=proof
            results.append(dict(**w,**proof,identical_tape_reused=False))
    _write(OUT,dict(results=results,protocol_sha256=_hash(R.PLAN),fresh_result_sha256=_hash(L.RESULT) if L.RESULT.exists() else None,
        direct_development_sha256=_hash(D.OUT) if D.OUT.exists() else None))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("--core",type=int,default=0);p.add_argument("--fresh-only",action="store_true");q=p.parse_args();run(q.core,q.fresh_only)
