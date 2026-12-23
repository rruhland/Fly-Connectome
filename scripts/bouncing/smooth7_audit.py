"""Matched Reactive 6 vs coordinated pitch replay on the recorded desk marks."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_glide import Glide
from scripts.continual.bounce_smooth7 import Coordinated
from .flow_audit import rounded
from .glide_audit import metrics,profile,response


def tape(model,data,damping,*,freeze=False):
    """Feedback after divergence stays fixed. The two reference histories differ."""
    from .practice import Replay
    trial = Replay(model,data)
    trial.damping = damping
    trial.pitch_projection.short_rise = True
    if freeze:
        inverse = trial.drop.learner.model
        bank = [inverse.coefficient(i+1) for i in range(len(inverse.gram))]
        inverse.coefficient = lambda h: bank[h-1].copy()
    verify = not freeze and data.get("damping")=="glide1" and type(damping) is Glide
    steps = []
    ref = np.asarray(data["exchanges"][0]["ref"][:5])
    for i,row in enumerate(data["exchanges"]):
        t = trial.session.last = row["sampled"]
        if "verified_gap" in row:
            trial.resume_verified(dict(row,ref=ref.tolist()))
        q = np.asarray(row["q"][:5])
        trial.observe(2*i,q,ref)
        request = trial.choose(q,ref)
        step = rounded(np.degrees(request*trial.stride))
        if t>=data["active"]:
            if trial.active!=data["active"]:
                raise ValueError("Release changed")
            if t in data["wrist_relay"]["holds"] and step.any():
                raise ValueError("Nonzero optical hold")
            steps.append(step)
        if verify or t<data["active"] or (
                t==data["active"] and
                np.allclose(row["request"],request,atol=1.e-8,rtol=0.)):
            if not np.allclose(row["request"],request,atol=1.e-8,rtol=0.):
                raise ValueError(f"Unmatched baseline at {i}")
            ref = np.asarray(row["issued"][:5])
        else:
            ref = ref+np.radians(step)
        trial.acknowledge(ref)
    return np.asarray(steps),trial.window.vertical


def describe(step,vertical):
    result = metrics(step,vertical)
    # Include every rounded reversal, even a single count. A smaller
    # opposing step can cross the legacy 0.18 degree reporting threshold.
    a,b = step[:-1,1:4],step[1:,1:4]
    opposed = a*b<0.
    cancelled = np.minimum(abs(a),abs(b))[opposed]
    opening = step[0,1:4]
    result.update(first_mm=round(float(1000*np.radians(opening)@vertical),3),
                  max_opening_deg=round(float(abs(opening).max()),3),
                  all_reversals=int(opposed.sum()),opposed_deg=round(float(cancelled.sum()),3),
                  all_three=int((abs(opening)>.04).all()))
    return result


def compare(model,data,*,controls=False):
    variants = dict(glide=Glide, coordinated=Coordinated)
    if controls:
        variants.update(share=lambda:Coordinated(feedback=False),
                        feedback=lambda:Coordinated(share=False))
    stats = {}
    profiles = []
    for key,make in variants.items():
        step,vertical = tape(model,data,make())
        stats[key] = describe(step,vertical)
        if key in ("glide","coordinated"):
            profiles.append(profile(step))
            if controls:
                step,_ = tape(model,data,make(),freeze=True)
                stats[key+"_frozen"] = describe(step,vertical)
    rows = [r for r in data["exchanges"] if r["sampled"]>=data["active"]]
    q = np.degrees([r["q"][1:4] for r in rows])
    measured = q-q[0]
    # Fit the lag bank against the *recorded* commands, which may predate
    # Glide. Never fit the model to responses from a different controller.
    recorded = np.degrees([np.subtract(r["issued"][:5],r["ref"][:5]) for r in rows])
    error = np.mean(abs(profile(recorded)-measured[:,None,:]),axis=0)
    return stats,(np.stack(profiles),measured,error)


def audit(folder,*,controls=False,earlier=False):
    from .practice import CL694
    model = CL694()
    groups = {}
    for path in sorted(folder.glob("*.json")):
        d = json.loads(path.read_bytes())
        if (d.get("strong_wrist")!=("measured1" if earlier else "measured2")
                or d.get("damping") not in ("feedback1","glide1") or "lateral7" in d
                or d["summary"].get("demo") or d["active"] is None
                or sum(r["sampled"]>=d["active"] for r in d["exchanges"])<5):
            continue
        key = d["damping"]
        groups.setdefault(key,{})[path.name] = compare(model,d,controls=controls)
    result = {}
    for panel,runs in groups.items():
        drops = {name:row[0] for name,row in runs.items()}
        scores = {}
        for mode,desc in next(iter(drops.values())).items():
            rows = [d[mode] for d in drops.values()]
            scores[mode] = {key:round(float(np.mean([r[key] for r in rows])),3) for key in desc}
            for k in ("reversals","all_reversals","flat_start","all_three"):
                scores[mode][k] = sum(r[k] for r in rows)
        if len(runs)>1:
            for name,(_, (pair,q,_)) in runs.items():
                other = np.mean([row[1][2] for k,row in runs.items() if k!=name],axis=0)
                drops[name]["model"] = response(pair,q,other)
        result[panel] = dict(n=len(runs),means=scores,drops=drops)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path("runs/ready/drops"))
    parser.add_argument("--controls",action="store_true")
    parser.add_argument("--earlier",action="store_true")
    parser.add_argument("--detail",action="store_true")
    args = parser.parse_args()
    result = audit(args.folder,controls=args.controls,earlier=args.earlier)
    if not args.detail:
        for panel in result.values():
            panel.pop("drops")
    print(json.dumps(result,indent=2,allow_nan=False))
