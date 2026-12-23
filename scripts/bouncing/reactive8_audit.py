"""Replay Reactive 8 on private drop tapes, without opening hardware or checkpoints.

Reissue every historical command first. Run each alternative with its own
rounded references on fixed public observations. Preserve the historical
release context (including the held color samples and edge detector).
After divergence these are proposals, not new training or contact outcomes.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_response8 import update
from .flow_audit import rounded
from .response_model8 import fit, compare, feedback
from .smooth7_audit import describe

# Independently bracketed from the two local videos. Subtract 30–90 ms
# camera delay from the exposures around the second encounter. Offline only.
RETURN_MS = {"1798055941999498100":(300,410),"1798055948389627300":(252,360)}


def propose(model,d,weight,*,frozen=False,predict=None):
    from .practice import Replay
    trial = Replay(model,d)
    if weight is not None:
        trial.use_reactive8()
        trial.pitch_weight = weight
    if frozen:
        inv = trial.drop.learner.model
        bank = [inv.coefficient(i+1).copy() for i in range(len(inv.gram))]
        inv.coefficient = lambda h:bank[h-1].copy()
    a = d["active"]
    ref = np.asarray(d["exchanges"][0]["ref"][:5])
    tape = []
    for i,r in enumerate(d["exchanges"]):
        t = trial.session.last = r["sampled"]
        if "verified_gap" in r:
            trial.resume_verified(dict(r,ref=ref.tolist()))
        q = np.asarray(r["q"][:5])
        if predict is not None and t>=a:
            q[1:4] = predict(tape)
        trial.observe(2*i,q,ref)
        request = trial.choose(q,ref)
        if not np.isfinite(request).all() or np.max(abs(request))>.8:
            raise ValueError("Invalid action")
        step = rounded(np.degrees(request*trial.stride))
        if t>=a:
            if trial.active!=a or t in trial.reacquire.holds and step.any():
                raise ValueError("Trigger or optical hold changed")
            tape.append(step)
        elif step.any():
            raise ValueError("Movement while waiting")
        if weight is None and predict is None:
            if not np.allclose(request,r["request"],atol=1.e-8,rtol=0):
                raise ValueError("Original tape mismatch")
            ref = np.asarray(r["issued"][:5])
        else:
            ref = ref+np.radians(step)
        if np.max(abs(ref-trial.home))>np.radians(8.05):
            raise ValueError("Travel envelope exceeded")
        trial.acknowledge(ref)
    return trial,np.asarray(tape)


def stats(tape,vertical):
    out = describe(tape,vertical)
    pitch = tape[:,1:4]
    flat = (abs(pitch)<.04).all(axis=1)
    out["flat_reads"] = int(flat.sum())
    out["longest_hold"] = int(np.diff(np.flatnonzero(np.r_[True,~flat,True])).max()-1)
    out["whole_arm"] = int((abs(pitch)>.04).all(axis=1).sum())
    return out


def overlays(model,paths):
    """Replay intervening records too, so clip selection cannot change adaptation."""
    from .practice import replay_record
    from .response_model8 import _tape, estimate
    roots = {p.parent.parent for p in paths}
    if len(roots)!=1:
        raise ValueError("Select recorded Reactive 7 clips from one Ready folder")
    root = roots.pop()
    selected = {p.stem for p in paths}
    kernel = fit(root)
    output = {}
    weight = 0.
    home = None
    for p in sorted((root/"drops").glob("*.json")):
        d = json.loads(p.read_bytes())
        if ("lateral7" not in d or "stroke8" in d or d["summary"]["demo"]
                or d.get("speed_deg_s")!=100 or d.get("damping")!="glide1"):
            continue
        if home is None or not np.allclose(home,d["home"],rtol=0.,atol=1.e-8):
            weight = 0.
        home = d["home"]
        if p.stem in selected:
            replay_record(model,d)
            trial,steps = propose(model,d,weight)
            times,ack,q,_ = _tape(d)
            arm = trial.drop.player.arm
            angles = estimate(kernel,times,ack,q[0],steps)
            z = arm.pose(angles)[:,2]
            series = np.column_stack((times,1000*(z-z[0]),np.degrees(angles[:,1:4]-angles[0,1:4])))
            phases = [[round(1000*(t-d["active"]),3),phase] for t,phase in trial.stroke8.phases]
            speeds = compare(kernel,d,steps,arm,RETURN_MS.get(p.stem))
            output[p.stem] = dict(model8=series.round(3).tolist(),phases8=phases,speeds=speeds)
        weight = update(weight,d["exchanges"],d["active"])
    if set(output)!=selected:
        raise ValueError("The comparison needs Reactive 7 clips at 100 degrees/s")
    return output


def audit(root,*,controls=False,detail=False,limit=None):
    from .practice import CL694,replay_record
    model = CL694()
    kernel = fit(root)
    results = []
    weight = 0.
    for path in sorted((root/"drops").glob("*.json")):
        d = json.loads(path.read_bytes())
        if ("lateral7" not in d or "stroke8" in d or d["summary"]["demo"]
                or d.get("speed_deg_s")!=100 or d.get("damping")!="glide1"):
            continue
        replay_record(model,d)
        if results and not np.allclose(d["home"],home,rtol=0.,atol=1.e-8):
            weight = 0.
        home = d["home"]
        last = d["active"]
        variants = dict(r7=(None,False),r8=(weight,False))
        if controls:
            variants.update(frozen=(weight,True),fixed=(0.,False),servo7=(None,False),
                            servo8=(weight,False),fast8=(weight,False),slow8=(weight,False))
        runs = {}
        for label,(strength,freeze) in variants.items():
            delay = {"servo7":0.,"servo8":0.,"fast8":-12.,"slow8":12.}.get(label)
            predict = None if delay is None else feedback(kernel,d,delay_ms=delay)
            trial,steps = propose(model,d,strength,frozen=freeze,predict=predict)
            if len(steps)<3:
                break
            metrics = stats(steps,trial.window.vertical)
            response = compare(kernel,d,steps,trial.drop.player.arm,RETURN_MS.get(path.stem),
                               delay_ms=delay or 0.)
            metrics.update(response["proposed"])
            runs[label] = metrics
            if label=="r7":
                runs["measured"] = response["measured"]
            if label=="r8":
                times = [round(1000*(r["sampled"]-last)) for r in d["exchanges"] if r["sampled"]>=last]
                phases = {round(1000*(t-last)):p for t,p in trial.stroke8.phases}
                print(path.stem,round(weight,3),phases)
                if detail:
                    for t,step in zip(times,steps,strict=True):
                        print("%4d %-7s"%(t,phases.get(t,"")),step[1:4].round(2))
        weight = update(weight,d["exchanges"],last)
        if "r8" in runs:
            results.append(runs)
            if detail or path.stem in RETURN_MS:
                for k,r in runs.items():
                    print(k,r["first_mm_s"],r["return_mm_s"],r["return_range_mm_s"],
                          r["rms_deg_s2"],r.get("rms_deg"),r.get("longest_hold"))
        if limit and len(results)>=limit:
            break
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("runs/ready"))
    parser.add_argument("--detail",action="store_true")
    parser.add_argument("--controls",action="store_true")
    parser.add_argument("--limit",type=int)
    args = parser.parse_args()
    results = audit(**vars(args))
    for label in results[0]:
        print(label)
        for name in ("first_mm_s","rms_deg_s2","rms_deg","max_change_deg","flat_reads",
                     "whole_arm","longest_hold","all_reversals","peak_mm","first_mm"):
            vals = [r[label][name] for r in results if r[label].get(name) is not None]
            if vals:
                print(name,round(float(np.mean(vals)),3),vals)
