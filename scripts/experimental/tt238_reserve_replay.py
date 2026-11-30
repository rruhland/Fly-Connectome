"""Independently reissue each TT238 blind reserve tape, without rendering or planning."""

from pathlib import Path
from time import process_time

import numpy as np

from . import tt238_modest_reserve as assay
from .tt4_transfer_trial import _hash, _read, _write
from .tt37_opponent_audit import CourtClearance

ROOT=assay.ROOT
OUTPUT=ROOT/"verification.json"


def run():
    data=_read(assay.OUT)
    plan=_read(assay.PLAN)
    if not data["complete"] or data["protocol"]!=_hash(assay.PLAN):
        raise ValueError("Need all four completed physical cases of the same protocol")
    for k,v in plan["inputs"].items():
        if _hash(Path(k))!=v:
            raise ValueError("Changed source replay")
    t=assay.native
    t.timing.station.nice_required()
    station=assay.camera.STATION
    notes=[]
    start=process_time()
    with station.station(_read(station.PLAN),"center",cameras=False):
        a=t.MP.arena(width=64,height=48)
        cad=t.MP.arena(width=64,height=48,detail="cad")
        try:
            guard=CourtClearance(cad.model,articulated=True)
            for d in data["rows"]:
                p=d["case"]; archived=assay.camera.recording(p); x=d["modest_blind"]
                snapshot=t.prefix(a,archived,p["card"],0)
                new=t.replay(a,snapshot,p["card"],archived,np.asarray(x["actions"]),guard)
                if (new["event_sha256"]!=x["event_sha256"] or new["landed"]!=x["actual_paid"]
                        or new["answered"]!=x["powered_answer"] or new["near_shot_netted"]!=x["referee_net_help"]
                        or not new["same_receive_line"] or new["clearance"]["penetration_samples"]):
                    raise ValueError("Independent direct actuator tape failed")
                rad=new["actual"]
                notes.append(dict(id=p["card"]["id"],actual_paid=new["landed"],
                                  powered_answer=new["answered"],net=new["near_shot_netted"],
                                  radius_m=None if rad is None else rad["radius"], n=len(new["controls"]),
                                  event_sha256=new["event_sha256"],clearance=new["clearance"]))
        finally:
            a.close()
            cad.close()
    out=dict(protocol=_hash(assay.PLAN),physical=_hash(assay.OUT),rows=notes,cpu_s=process_time()-start)
    _write(OUTPUT,out)
    print([(r["id"],r["actual_paid"],r["powered_answer"],r["net"]) for r in notes],flush=True)


if __name__=="__main__":
    run()
