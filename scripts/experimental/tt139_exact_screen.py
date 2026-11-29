"""Replay fixed physical exposures and compare genuinely rendered RGB samples."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt139_observer_profile as archived
from .tt129_failed_context import mpc,school
from .tt139_exact_retina import PboRetina,BgraRetina,SameExposureWide,StagedRetina
from .tt91_packed_retina import CulledMonoRetina
from .tt91_retina_benchmark import packet
from .tt75_dense_fit import DenseFlight
from .tt4_transfer_trial import _hash,_read,_write

ROOT=archived.ROOT
SETTINGS=Path("artifacts/tt75/forward-only/fresh-dense.protocol.json")
SOURCE=archived.SOURCE
FACTORIES={"reference":CulledMonoRetina,"native-read":BgraRetina,"pbo":PboRetina,"same-wide":CulledMonoRetina,"staged":StagedRetina}
STOPS={"screen":[(0,76)],"stage-screen":[(0,76)],"parity":[(2,140),(6,97),(7,130)]}


class Wide:
    def __init__(self,camera):self.camera=camera;self.renders=0;self.cpu=0.
    def capture(self):
        now=process_time();out=self.camera.capture();self.cpu+=process_time()-now
        self.renders+=1
        return out


def same_frames(a,b):
    if a is None or b is None:return a is b
    return all(np.array_equal(a[k],b[k]) for k in ("left","right"))


def run(stage,technique):
    data=_read(SOURCE);settings=_read(SETTINGS)["settings"]
    report=dict(source=_hash(SOURCE), settings=_hash(SETTINGS), stage=stage,
                stops=STOPS[stage],rows=[],complete=False)
    names=["reference","native-read","pbo"] if stage=="screen" else ["reference","staged" if stage=="stage-screen" else technique]
    report["modes"]=names
    with school.enabled(),mpc.centered(data["ready"]):
        for i,max_step in STOPS[stage]:
            c,tape=data["cards"][i],data["rows"][i]
            a=mpc.arena();cam,rig,*_=mpc.resources(a)
            # Independent role histories, one physical world.
            wide={k:(SameExposureWide(cam,lambda:float(a.data.time)) if stage=="parity" and k!="reference" else Wide(cam)) for k in names}
            retina={k:FACTORIES[k](a,rig,wide[k]) for k in names}
            flight={k:DenseFlight(retina[k].period,settings) for k in names}
            diff=Counter(); fits=Counter(); actor_wide=Counter(); starts=[]; next_stamp=0.; fit_cpu=Counter()
            saved_points=tape["forward_observer"]["public_points"]

            def expose(now):
                nonlocal next_stamp
                issued={}
                for k in np.roll(names,len(starts)%len(names)):
                    q,_,details=retina[k].capture(now)
                    issued[k]=(q,details)
                    flight[k].ingest(now,q)
                stamp=len(starts)
                starts.append(now);next_stamp+=1/120
                before,cover=issued["reference"]
                if stamp<len(saved_points):
                    row=saved_points[stamp]
                    diff["archived_times"]+=abs(now-row["time"])>1e-10
                    diff["archived_xyz"]+=not np.array_equal(before,row["point"])
                for k,(point,detail) in issued.items():
                    if k=="reference":continue
                    diff[k+"_paired_exposures"]+=1
                    same=cover is None and detail is None or cover is not None and detail is not None and same_frames(cover["frames"],detail["frames"])
                    diff[k+"_rgb_exposures_differ"]+=not same
                    if cover and detail:
                        diff[k+"_rgb_bytes"]+=sum(detail["frames"][x].size for x in ("left","right"))
                        diff[k+"_rgb_bytes_differ"]+=int(sum(np.count_nonzero(detail["frames"][x]!=cover["frames"][x]) for x in ("left","right")))
                    diff[k+"_centers_differ"]+=not np.array_equal(point,before)

            def actor_frame():
                out={}
                for k in names:
                    s=process_time();out[k]=wide[k].capture();actor_wide[k]+=process_time()-s
                for k in names[1:]:
                    diff[k+"_actor_wide_frames"]+=1
                    diff[k+"_actor_wide_differ"]+=not same_frames(out["reference"],out[k])

            contact=a._contacts
            def watched(incoming):
                contact(incoming)
                t=float(a.data.time)
                if t>=next_stamp-1e-8 and not (a.terminated or a.truncated):expose(t)

            try:
                a.launch(tape["shot"],card=c);a.partner.reset(seed=c["seed"])
                with patch.object(a,"_contacts",watched):
                    expose(0.)
                    for tick,cmd in enumerate(tape["actions"][:max_step]):
                        if stage=="parity" and tick%2==0:actor_frame()
                        answers={}
                        for k in names:
                            t=process_time();answers[k]=packet(flight[k].fit(tick*a.control_dt));fit_cpu[k]+=process_time()-t
                        for k,new in answers.items():
                            fits[k+"_uses"]+=new is not None
                            if k!="reference":fits[k+"_different"]+=new!=answers["reference"]
                        a.exchange(np.asarray(cmd),mpc.FAR_COMMAND)
                stats={}
                for k in names:
                    ret=retina[k];cr=ret.crop;w=wide[k]
                    stats[k]=dict(cpu_s=ret.cpu, exposes=ret.calls, valid=ret.valid,wide_requests=ret.wide_calls,
                      wide_physical=w.renders,wide_hits=getattr(w,"hits",0),wide_cpu_s=w.cpu,
                      ordinary_wide_cpu_s=actor_wide[k],fit_cpu_s=fit_cpu[k],prep_cpu_s=cr.prepare_cpu,
                      raster_plus_fetch_cpu_s=cr.render_cpu,draw_cpu_s=getattr(cr,"draw_cpu",None),
                      fetch_cpu_s=getattr(cr,"fetch_cpu",None),fallback=getattr(cr,"fallback",None))
                report["rows"].append(dict(id=c["id"],controls=min(max_step,len(tape["actions"])),
                   comparisons=dict(diff),fit=dict(fits),stats=stats))
                print(c["id"],dict(diff),{k:round(s["cpu_s"],3) for k,s in stats.items()},flush=True)
            finally:
                for r in retina.values():r.close()
                cam.renderer._gl_context.make_current();cam.close();a.close()
    report["complete"]=True
    _write(ROOT/({"screen":"raw-screen.json","stage-screen":"staged-screen.json"}.get(stage,"prefix-parity.json")),report)


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("stage",choices=STOPS)
    q.add_argument("--technique",choices=("same-wide",),default="same-wide")
    a=q.parse_args();run(a.stage,a.technique)
