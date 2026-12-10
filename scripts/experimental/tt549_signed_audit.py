"""Grade the two new label arms directly and independently verify changed legal openings."""
from argparse import ArgumentParser
import os
from unittest.mock import patch
from . import tt549_signed_onset as D, tt462_streak_witness as W
from .tt4_transfer_trial import _hash, _read, _write

OUT=D.ROOT/"label-contrast.json"


def run(core):
    os.sched_setaffinity(0,{core})
    S=D.S;p=D.seal();summary=_read(D.RESULT)
    rows=[]
    for stage,ids in (("fresh",range(6)),("retained",[v["index"] for v in p["retained"]])):
        for i in ids:
            rt,sg=[_read(D.dest(stage,i,r)) for r in D.ROLES[1:]]
            q=D.match_pair(rt,sg)
            rows.append(dict(stage=stage,index=i,id=rt["points"][0]["card"]["id"],reference=rt["returns"],signed=sg["returns"],
                physical=q,applied={t:sum(o["max_delta"]>.025 for z in r["points"]for o in z["onsets"])
                    for t,r in zip(D.ROLES[1:],(rt,sg))},
                onset_clocks={t:sum(len(z["onsets"]) for z in r["points"])for t,r in zip(D.ROLES[1:],(rt,sg))}))
    # Causal evidence goes to the first opposite paid result in either direction
    # on exact incoming balls. No new action rule or practice run is selected.
    known=[]
    for state in ([True,False],[False,True]):
        q=next((r for r in rows
                if r["physical"]["first_playable"] and r["physical"]["first_playable"]["exact_signed_prefix"]
                 and r["physical"]["first_playable"]["legal"]==state),None)
        if q:known.append(q)
    R=[]
    ready=_read(S.C.NEAR.source.PLAN)["ready"]
    with (S.C.speed.fast_court(),W.court(ready) as (a,cad),S.C.NEAR.local.partner.enabled([]),
          patch.object(S.M.C.core,"draw",S.C.plan.DRAW)):
        for z in known:
            i=z["physical"]["first_playable"]["point"]
            for role in D.ROLES:
                f=(D.old.stock(z["index"]) if z["stage"]=="retained" and role=="stock" else D.dest(z["stage"],z["index"],role))
                d=_read(f)
                if len(d['points'])<=i:continue
                q=d['points'][i];g=W.replay_point(a,cad,q,role)
                if not g['clearance']['clear']:raise ValueError("Signed native point collided")
                W.validate_record(g,q,q["opening_count"])
                R.append(dict(id=z['id'],role=role,point_index=i,sha256=_hash(f),native=g))
    _write(OUT,dict(protocol_sha256=_hash(D.PLAN),native_summary_sha256=_hash(D.RESULT),
        rows=rows,selected_signed_native_witness=R))
    return rows


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("--core",type=int,default=0);run(p.parse_args().core)
