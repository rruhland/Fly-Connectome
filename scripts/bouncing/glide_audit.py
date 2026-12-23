"""Matched closed-reference replay on fixed camera and encoder tapes. No I/O to devices."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_glide import Glide
from .flow_audit import rounded,paths


def metrics(step,vertical):
    pitch = step[:,1:4]
    delta = np.diff(pitch,axis=0)
    motion = (np.abs(pitch)>.18)
    reversals = (pitch[1:]*pitch[:-1]<0.) & motion[1:] & motion[:-1]
    height = np.radians(pitch.cumsum(axis=0))@vertical*1000
    return dict(rms_deg=round(float(np.sqrt(np.mean(delta**2))),4),
                max_change_deg=round(float(np.max(abs(delta))),3),
                reversals=int(reversals.sum()),
                flat_start=int((abs(pitch[:5])<1.e-7).all(axis=1).sum()),
                goal_67_mm=round(float(height[2]),2),peak_mm=round(float(height.max()),2),
                end_mm=round(float(height[-1]),2))


def proposal(model,data,mode,*,freeze=False):
    """Each arm of the comparison consumes its own rounded targets.

    Observed encoders stay fixed after divergence. Adaptation occurs in a
    disposable replay, never in the saved motor. Do not score ball outcomes.
    """
    from .practice import Replay
    trial = Replay(model,data)
    if mode!="original":
        trial.damping = Glide(carry=mode in ("carry","combined","both"),
                              brake=mode in ("brake","combined","both"))
        trial.pitch_projection.short_rise = mode in ("rise","combined")
    if freeze:
        inverse = trial.drop.learner.model
        bank = [inverse.coefficient(i+1) for i in range(len(inverse.gram))]
        inverse.coefficient = lambda h: bank[h-1].copy()
    steps = []
    ref = None
    for i,row in enumerate(data["exchanges"]):
        now = trial.session.last = row["sampled"]
        if ref is None:
            ref = np.asarray(row["ref"][:5])
        if "verified_gap" in row:
            trial.resume_verified(dict(row,ref=ref.tolist()))
        q = np.asarray(row["q"][:5])
        trial.observe(2*i,q,ref)
        request = trial.choose(q,ref)
        step = rounded(np.degrees(request*trial.stride))
        if now>=data["active"]:
            if trial.active!=data["active"]:
                raise ValueError("Release changed")
            if now in data["wrist_relay"]["holds"] and step.any():
                raise ValueError("Nonzero optical hold")
            steps.append(step)
        if not freeze and (mode=="original" or now<=data["active"]):
            if not np.allclose(row["request"],request,atol=1.e-8,rtol=0.):
                raise ValueError(f"Unmatched baseline at exchange {i}")
            ref = np.asarray(row["issued"][:5])
        else:
            ref = ref+np.radians(step)
        trial.acknowledge(ref)
    return np.asarray(steps),trial.window.vertical


def profile(step):
    """Forward responses to this tape across the existing servo hypotheses."""
    return paths(step[:,1:4].cumsum(axis=0))[:-1]


def compare(model,data,*,controls=False):
    original,vertical = proposal(model,data,"original")
    out = dict(original=metrics(original,vertical))
    for mode in (("brake","carry","both","rise","combined") if controls else ("combined",)):
        steps,_ = proposal(model,data,mode)
        if not np.array_equal(original[0],steps[0]):
            raise ValueError("First step changed")
        out[mode] = metrics(steps,vertical)
    paired = np.stack([profile(s) for s in (original,steps)])
    q = np.degrees([r["q"][1:4] for r in data["exchanges"] if r["sampled"]>=data["active"]])
    measured = q-q[0]
    error = np.mean(abs(paired[0]-measured[:,None,:]),axis=0)
    if controls:
        for mode in ("original","combined"):
            steps,_ = proposal(model,data,mode,freeze=True)
            out[mode+"_frozen"] = metrics(steps,vertical)
    return out,(paired,measured,error)


def response(paired,measured,other):
    """Evaluate each drop with response weights from the *other* recordings."""
    weights = np.exp(-(other-other.min(axis=0))/.045)
    weights /= weights.sum(axis=0)
    predicted = (paired*weights).sum(axis=2)
    def describe(q):
        accel = np.diff(q,n=2,axis=0)*30**2
        return dict(rms_deg_s2=round(float(np.sqrt(np.mean(accel**2))),1),
                    max_deg_s2=round(float(abs(accel).max()),1))
    return dict(observed=describe(measured),original=describe(predicted[0]),
                combined=describe(predicted[1]),
                baseline_mae_deg=np.mean(abs(predicted[0]-measured),axis=0).round(3).tolist())


def audit(folder,*,controls=False,earlier=False):
    from .practice import CL694
    model = CL694()
    results,models = {},{}
    for path in sorted(folder.glob("*.json")):
        d = json.loads(path.read_bytes())
        if (d.get("strong_wrist")!=("measured1" if earlier else "measured2")
                or d.get("damping")!="feedback1"
                or d["summary"].get("demo") or d["active"] is None
                or sum(r["sampled"]>=d["active"] for r in d["exchanges"])<5):
            continue
        results[path.name],models[path.name] = compare(model,d,controls=controls)
    if not results:
        raise ValueError("Need Reactive 5 recordings")
    groups = {}
    for mode in next(iter(results.values())):
        rows = [r[mode] for r in results.values()]
        groups[mode] = {k:round(float(np.mean([r[k] for r in rows])),3)
                        for k in ("rms_deg","max_change_deg","goal_67_mm","peak_mm","end_mm")}
        for k in ("flat_start","reversals"):
            groups[mode][k] = sum(r[k] for r in rows)
    if len(models)>1:
        for name,(paired,measured,_) in models.items():
            other = np.mean([row[2] for k,row in models.items() if k!=name],axis=0)
            results[name]["model"] = response(paired,measured,other)
    return dict(n=len(results),groups=groups,drops=results)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path("runs/ready/drops"))
    parser.add_argument("--controls",action="store_true")
    parser.add_argument("--earlier",action="store_true",help="Transfer to earlier damped recordings")
    parser.add_argument("--detail",action="store_true")
    args = parser.parse_args()
    result = audit(args.folder,controls=args.controls,earlier=args.earlier)
    if not args.detail:
        result.pop("drops")
    print(json.dumps(result,indent=2,allow_nan=False))
