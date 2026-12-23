"""Compare pre-trigger decisions on matching native observations and local JPEG clips."""
import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from scripts.continual.bounce_grip7 import GuardedGrip
from scripts.continual.bounce_measured import GuardedGap


def records(data):
    if data.get("profile")=="wait1":
        for row in data["rows"]:
            yield row["stamp"],row["sampled"],row["marks"],row["wrist"]
    else:
        for sample,marks,wt in zip(data["samples"],data["marks"],data["onset"]["wrist"],strict=True):
            yield sample["stamp"],sample["sampled"],marks,wt


def start(data,factory,images=None):
    """Stop numeric comparison at the historical trigger. Later decisions lack image evidence."""
    waiting = data.get("profile")=="wait1"
    details = data if waiting else data["onset"]
    blade = data["blade"] if waiting else data["survey"]["blade"]
    kwargs = {}
    if images is None:
        kwargs = dict(replay=details["context"],checks=details["separation"],edges=details["edge1"],
                      observations=details["grip1"],gaps=details["gap_grip"])
    tracker = factory(blade,timing=[],enabled=details["edge_enabled"],**kwargs)
    if images is None:
        tracker.expected_skips = details["ignored_jumps"]
    for t,read,(face,ball,wrist),wt in records(data):
        if images is not None:
            if t not in images:
                continue
            gray,tracker.color,transform = images[t]
            tracker.frame = t,gray,transform
        elif not waiting and read>data["active"]:
            break
        tracker.timing.append(wt)
        tracker.observe(t,ball,wrist,face)
        if tracker.released:
            break
    if images is None:
        tracker.verify()
    if tracker.released:
        return read,tracker.cue
    return None,None


def images_for(clip,data):
    """Remeasure finger motion on JPEGs at the original native detector marks and transforms."""
    transforms = dict(data["table_transforms"])
    frames = {}
    with ZipFile(clip) as z:
        meta = json.loads(z.read("frames.json"))
        if meta["active"]!=data["active"]:
            raise ValueError("Clip does not match trigger")
        for row in meta["table"]:
            t = row["stamp"]
            img = cv2.imdecode(np.frombuffer(z.read(row["key"]),np.uint8),1)
            transform = transforms.get(t)
            frames[t] = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),img,None if transform is None else np.array(transform)
    return frames


def audit(root):
    summary = Counter()
    changes,clips = {},{}
    for path in [*sorted((root/"drops").glob("*.json")),*sorted((root/"waiting"/"locks").glob("*.json"))]:
        data = json.loads(path.read_bytes())
        waiting = data.get("profile")=="wait1"
        context = data if waiting else data.get("onset",{})
        if "gap_grip" not in context or context.get("grip7"):
            continue
        prior,new = [start(data,f) for f in (GuardedGap,GuardedGrip)]
        if prior[0]!=data.get("active"):
            raise ValueError(f"Original activation mismatch for {path.name}")
        key = "wait" if waiting else "drop"
        if prior==new:
            summary[key+"_unchanged"] += 1
        else:
            summary[key+"_changed"] += 1
            changes[path.name] = [prior,new]
        clip = root/"clips"/(path.stem+".zip")
        if not waiting and clip.exists():
            images = images_for(clip,data)
            clips[path.name] = [start(data,f,images) for f in (GuardedGap,GuardedGrip)]
    return dict(summary=summary,changes=changes,jpeg_with_logged_marks=clips)


def rendered(seed,case,patches,*,offset):
    """Use the early optical audit's 20/30 Hz exposure and dropout fixtures."""
    from .carry_audit import displacement,exposures
    from .exposure_score import Exposure
    from .plate_score import BODIES
    from .ready_views import PersistentStreak,small_recovery
    from scripts.continual.bounce_rim import rim_face
    from scripts.continual.bounce_scene import IDENTITY

    rng = np.random.default_rng(seed)
    cam = Exposure(BODIES["bright" if seed%2 else "room"],rng,face=rim_face)
    cam.ball_r = 12+(seed//2)%4
    cam.scale = cam.ball_r/.020
    cam.r = 3.8*cam.ball_r
    blade = np.r_[cam.origin,cam.r]
    tracks = [cls(blade,timing=[]) for cls in (GuardedGap,GuardedGrip)]
    detector = PersistentStreak()
    times = [None,None]
    shutter = np.linspace(-cam.shutter,0.,9)
    for i,(t,frame,ball,wrist,face) in enumerate(exposures(cam,rng,seed,case,patches)):
        detector.locate(t,frame)
        if ball is None:
            ball = small_recovery(detector,t,frame)
        wt = [t,t]
        if offset:
            phase = .014 if seed%2 else .022
            def mean(dt):
                return np.mean([displacement(case,t+s+dt) for s in shutter])
            wrist[1] += 1000*(mean(phase)-mean(0.))
            if (i+seed)%4==0:
                wrist = wt = None
            if (i+seed)%7==0:
                ball = None
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        for j,tracker in enumerate(tracks):
            if not tracker.released:
                tracker.frame = t,gray,IDENTITY
                tracker.color = frame
                tracker.timing.append(wt)
                tracker.observe(t,ball,wrist,face)
                if tracker.released:
                    times[j] = t
        if all(tracker.released for tracker in tracks):
            break
    return times


def stress(folder,first,count):
    from .early_optical_audit import FALL,HELD
    from .grip_pixels import hands
    patches = hands(folder)
    result = {}
    for offset,begin in ((False,first),(True,first+500)):
        panel = result["skew_and_missing" if offset else "synchronous"] = {}
        for kind,cases in (("releases",FALL),("carried",HELD)):
            counts = Counter()
            changed,carried = [],[]
            for case in cases:
                for seed in range(begin,begin+count):
                    a,b = rendered(seed,case,patches,offset=offset)
                    counts["total"] += 1
                    counts["prior"] += a is not None
                    counts["new"] += b is not None
                    if a!=b:
                        changed.append([case,seed,a,b])
                    if kind=="carried" and b is not None:
                        carried.append([case,seed,b])
            panel[kind] = dict(counts,changed=changed,carried_triggers=carried)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("runs/ready"))
    parser.add_argument("--stress",action="store_true")
    parser.add_argument("--hands",type=Path,default=Path("runs/visibility/held"))
    parser.add_argument("--first",type=int,default=690100)
    parser.add_argument("--count",type=int,default=16)
    cv2.setNumThreads(1)
    args = parser.parse_args()
    result = audit(args.root)
    if args.stress:
        result["stress"] = stress(args.hands,args.first,args.count)
    print(json.dumps(result,indent=2))
