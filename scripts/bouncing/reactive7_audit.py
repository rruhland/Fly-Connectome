"""Offline Reactive 6/7 comparison from the same public recordings.

After the proposals diverge, encoder and camera observations are fixed.
The continuation after log end uses a frozen terminal encoder vector. It
can test whether a command would be proposed, never whether it would land.
"""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from scripts.continual.bounce_edge_grip import black_face
from scripts.continual.bounce_lateral7 import handle_direction
from .flow_audit import rounded
from .smooth7_audit import describe
from .reacquire7_audit import clips,extension


def pose_direction(archive):
    views = [[],[]]
    with ZipFile(archive) as z:
        info = json.loads(z.read("frames.json"))
        for row in info["table"]:
            if row["stamp"]>=info["active"]-.10:
                break
            b = cv2.imdecode(np.frombuffer(z.read(row["key"]),np.uint8),1)
            for frames,image in zip(views,(b,cv2.flip(b,1))):
                face,shape = black_face(image)
                frames.append(dict(stamp=row["stamp"],blade=face,shape=shape,
                                   gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)))
    return tuple(map(handle_direction,views))


def compare(model,data,tip,*,frozen=False,tail=None):
    from .practice import Replay,EndTrial
    d = dict(data,damping="glide1")
    if tip is not None:
        d.update(lateral7=dict(tip=tip),onset=dict(d["onset"],grip7=True))
    trial = Replay(model,d)
    if frozen:
        inv = trial.drop.learner.model
        saved = [inv.coefficient(i+1).copy() for i in range(len(inv.gram))]
        inv.coefficient = lambda h:saved[h-1].copy()
    rows = list(d["exchanges"])
    if tail:
        terminal = d["terminal_feedback"]
        rows.append(terminal)
        reads,extra,marks,wrist = tail
        for r,m,w in zip(extra,marks,wrist,strict=True):
            trial.frames_by_read.setdefault(r["sampled"],[]).append(
                dict(r,stereo=False,marks=m,wrist_time=w))
        rows.extend(dict(terminal,sampled=t) for t in reads)
    a = d["active"]
    ms = lambda t:round((t-a)*1000)
    steps = []
    after = []
    ref = np.asarray(rows[0]["ref"][:5])
    for i,row in enumerate(rows):
        t = trial.session.last = row["sampled"]
        if "verified_gap" in row:
            trial.resume_verified(dict(row,ref=ref.tolist()))
        q = np.asarray(row["q"][:5])
        try:
            trial.observe(2*i,q,ref)
            if t==a and trial.active is None and trial.frames.track.vetoes:
                return dict(veto=True)
            request = trial.choose(q,ref)
        except ValueError as exc:
            if (str(exc)=="Optical reconstruction mismatch" and t==a and
                    trial.active is None and trial.frames.track.vetoes):
                return dict(veto=True)
            raise
        except EndTrial as exc:
            if not tail or i<len(d["exchanges"]) or str(exc)!="Optical stream expired":
                raise
            after.append([ms(t),"expired"])
            break
        step = rounded(np.degrees(request*trial.stride))
        if t>=a:
            if trial.active!=a or not np.isfinite(step).all():
                raise ValueError("Changed trigger time or invalid proposal")
            if t in trial.reacquire.holds and step.any():
                raise ValueError("Motion during optical hold")
            if i>=len(d["exchanges"]):
                after.append([ms(t),step.round(3).tolist()])
            else:
                steps.append(step)
        ref = ref+np.radians(step)
        if np.max(abs(ref-trial.home))>np.radians(8.05):
            raise ValueError("Outside travel envelope")
        trial.acknowledge(ref)
    if len(steps)<3:
        return dict(short=True)
    out = describe(np.array(steps),trial.window.vertical)
    out["resume"] = list(map(ms,trial.reacquire.resumed))
    out["cues"] = [[ms(t),*rest] for t,_,*rest in trial.lateral.events] if trial.lateral else []
    out["after"] = after
    return out


def audit(root,controls=False):
    from .practice import CL694,replay_record
    model = CL694()
    runs = []
    paths = sorted((root/"drops").glob("*.json"))
    for path in paths:
        d = json.loads(path.read_bytes())
        if (d.get("speed_deg_s")!=100 or d.get("strong_wrist")!="measured2"
                or "lateral7" in d or d["summary"]["demo"]):
            continue
        replay_record(model,d)
        file = root/"clips"/(path.stem+".zip")
        tip,tail = 1,None  # Earlier numeric logs assume the same right-facing side view.
        if file.exists():
            tip,mirror = pose_direction(file)
            print(path.stem,"tip, mirror",tip,mirror)
            camera = clips(file,d)
            if d["terminal_feedback"] and camera["table"][-1]["stamp"]>d["terminal_feedback"]["sampled"]:
                tail = extension(d,camera,.001*d["summary"]["table_processing_ms_p50_p95"][1])
        test = compare(model,d,tip,tail=tail)
        if test.get("veto") or test.get("short"):
            print(path.stem,test)
            continue
        trials = dict(r6=compare(model,d,None),r7=test)
        if controls:
            trials["no_side"] = compare(model,d,0,tail=tail)
            trials["r7_frozen"] = compare(model,d,tip,frozen=True,tail=tail)
        runs.append(trials)
        print(path.stem,"recovery",test["resume"],"side",len(test["cues"]),test["cues"][:1],
              "post-log",test["after"])
    totals = {}
    for label in runs[0]:
        stats = [r[label] for r in runs]
        totals[label] = dict(n=len(stats),reversals=sum(s["reversals"] for s in stats),
            all_reversals=sum(s["all_reversals"] for s in stats),
            flatter_first_steps=sum(s["flat_start"] for s in stats),
            three_axis_openings=sum(s["all_three"] for s in stats),
            **{k:round(float(np.mean([s[k] for s in stats])),3)
               for k in ("rms_deg","goal_67_mm","peak_mm")})
    print(json.dumps(totals,indent=2))
    print("R7 lower, equal, higher step RMS",
          [sum(np.sign(r["r7"]["rms_deg"]-r["r6"]["rms_deg"])==i for r in runs) for i in (-1,0,1)])
    return runs


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("runs/ready"))
    parser.add_argument("--controls",action="store_true")
    args = parser.parse_args()
    audit(args.root,args.controls)
