"""Compare release opportunities in saved logs and decisions on rendered pairs."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.continual.bounce_grip import Grip
from scripts.continual.bounce_sighting import Sighting, paired
from .desk import DeskFrames


def opportunities(data):
    """Old logs contain timings and marks, not the relevant finger pixels."""
    frames = DeskFrames(data["survey"]["blade"],data["start"])
    frames.use_pause()
    frames.restore_context(data["onset"])
    track = frames.track
    found = []
    for sample,(face,mark,wrist),clock in zip(data["samples"],data["marks"],
                                              data["onset"]["wrist"],strict=True):
        if sample["sampled"]>=data["active"]:
            break
        t = sample["stamp"]
        frames.wrist_times.append(clock)
        if paired(track.blade,track.rest,track.previous,t,mark,wrist,face,frames.wrist_times):
            found.append(round(1000*(data["active"]-sample["sampled"]),1))
        track.observe(t,mark,wrist,face)
    return found


def logs(folder):
    counts = Counter()
    candidates = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_bytes())
        if (data.get("active") is None or data["summary"]["demo"]
                or "grip1" not in data.get("onset",{})):
            continue
        counts["drops"] += 1
        possible = opportunities(data)
        if possible:
            candidates[path.name] = possible
        if "sighting1" in data["onset"]:
            counts["instrumented"] += 1
            for row in data["onset"]["sighting1"]:
                counts[row[-1] or "unknown"] += 1
    return dict(counts=counts,earlier_marks_ms=candidates)


def waiting(data):
    """Find missing table observations after a lock with visible wrist descent.

    Marks are registered coordinates. The seed radius is approximate because
    recovery runs in raw image coordinates. Old logs have no recovery pixels.
    """
    if data.get("profile")!="wait1":
        raise ValueError("Expected a saved Ready waiting window")
    frames = DeskFrames(data["blade"],0.)
    frames.use_pause()
    frames.restore_context(data)
    track = frames.track
    rows = []
    prior = None
    for row in data["rows"]:
        t = row["stamp"]
        face,mark,wrist = row["marks"]
        frames.wrist_times.append(row["wrist"])
        if track.rest is not None and wrist is not None and row["wrist"] is not None:
            when,*_,(u,v,a) = track.rest
            down = (wrist[1]-v)/a
            if (mark is None and prior is not None and t-when<.215 and down>.32
                    and abs(wrist[0]-u)<.75*a and 0.<t-prior["stamp"]<.115):
                rows.append(dict(stamp=t,arm_drop_radii=round(float(down),3),
                                 preceding=prior))
        if mark is not None:
            prior = dict(stamp=t,radius_px=round(mark[2],2))
            if track.rest is not None and track.previous is not None:
                _,_,y,r,_,(_,v,a) = track.rest
                dt = t-track.previous[0]
                if dt>0:
                    prior.update(table_drop_radii=round(float((mark[1]-y)/r),3),
                                 arm_drop_radii=round(float((wrist[1]-v)/a),3) if wrist is not None else None,
                                 table_m_s=round(float((mark[1]-track.previous[2])*.020/r/dt),3))
        track.observe(t,mark,wrist,face)
    return rows


def pixels(seed,case,patches):
    """Feed identical exposures and wrists to conventional and early profiles."""
    from scripts.continual.bounce_rim import rim_face
    from scripts.continual.bounce_scene import IDENTITY
    from .carry_audit import exposures
    from .exposure_score import Exposure
    from .plate_score import BODIES
    rng = np.random.default_rng(seed)
    cam = Exposure(BODIES["bright" if seed%2 else "room"],rng,face=rim_face)
    if cam.reference is None:
        return None
    timing = []
    pair = [cls(cam.reference,timing=timing) for cls in (Grip,Sighting)]
    times = [None,None]
    for t,frame,mark,wrist,face in exposures(cam,rng,seed,case,patches):
        timing.append([t,t])
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        for i,tracker in enumerate(pair):
            if not tracker.released:
                tracker.frame = t,gray,IDENTITY
                tracker.color = frame
                tracker.observe(t,mark,wrist,face)
                if tracker.released:
                    times[i] = round(1000*t,1)
        if all(tracker.released for tracker in pair):
            break
    return times,pair[1].sightings


def compare(first,count,patches):
    result = {}
    for case in ("fall","open","follow","hold","tremor","slow","fast","ease",
                 "lurch","plunge","brake","dash"):
        tally = Counter()
        for seed in range(first,first+count):
            observed = pixels(seed,case,patches)
            if observed is None:
                continue
            (a,b),proofs = observed
            tally["pairs"] += 1
            tally["prior"] += a is not None
            tally["new"] += b is not None
            tally["advanced"] += b is not None and (a is None or b<a)
            tally["delayed"] += a is not None and (b is None or a<b)
            tally["premature"] += b is not None and b<0.
            for row in proofs:
                tally[row[-1] or "unknown"] += 1
        result[case] = tally
    return result


def blur(first,count):
    """Replay a small ball with shutter blur or remove it after acquisition."""
    from scripts.continual.bounce_sighting_blur import small_recovery
    from .desk_pixels import scene
    from .exposure_score import expose
    from .ready_views import PersistentStreak
    result = {}
    for fps,light in ((20,1.),(20,.49),(30,1.),(30,.49)):
        score = Counter()
        for seed in range(first,first+count):
            rng = np.random.default_rng(seed)
            background = scene(rng)
            x,y = rng.integers(350,422),rng.integers(310,369)
            r = int(rng.integers(12,16))
            cv2.ellipse(background,(x,y+4),(round(3.8*r),16),0,0,360,(25,35,200),-1)
            cv2.ellipse(background,(x,y),(round(3.8*r),16),0,0,360,(16,17,18),-1)
            shutter,phase = rng.uniform(.71,.99)/fps,rng.uniform(0.,1.)/fps
            tint = rng.uniform(.9,1.1,3)*light
            color = np.array([20.,rng.uniform(103.,148.),235.])
            for condition in ("fall","blank","hold"):
                detector = PersistentStreak()
                for i in range(-3,round(.19*fps)):
                    t = i/fps+phase
                    frame = background.copy()
                    offsets = np.maximum(0.,np.linspace(t-shutter,t,11))
                    delta = 4.905*offsets**2 if condition=="fall" else np.zeros(11)
                    centers = np.c_[np.full(11,x),y-(.20-delta)*r/.020]
                    if i<0 or condition!="blank":
                        expose(frame,centers,r,color)
                    frame = cv2.LUT(frame,np.uint8(np.clip(
                        np.arange(256)[:,None]*tint,0,255)).reshape(256,1,3))
                    frame = cv2.GaussianBlur(frame,(5,5),1.1)
                    found = detector.locate(t,frame)
                    if i<0:
                        continue
                    score[condition] += 1
                    if condition=="fall" and found is not None:
                        error = np.linalg.norm(found[:2]-centers.mean(axis=0))
                        score["prior_good"] += int(error<r/2)
                    if found is not None:
                        continue
                    candidate = small_recovery(detector,t,frame)
                    if candidate is None:
                        continue
                    if condition!="fall":
                        score[condition+"_extra"] += 1
                    else:
                        error = np.linalg.norm(candidate[:2]-centers.mean(axis=0))
                        score["extra_good" if error<r/2 else "extra_bad"] += 1
        result[f"{fps}hz_light_{light}"] = score
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path("runs/ready/drops"))
    parser.add_argument("--waiting",type=Path,help="One Ready missed-drop JSON")
    parser.add_argument("--hands",type=Path)
    parser.add_argument("--first",type=int,default=253100)
    parser.add_argument("--count",type=int,default=0,help="Rendered trials per case")
    parser.add_argument("--blur",type=int,default=0,help="Small-disk scenes per frame-rate and light pair")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = logs(args.folder)
    if args.waiting:
        result["blank_table"] = waiting(json.loads(args.waiting.read_bytes()))
    if args.count:
        from .grip_pixels import hands
        result["rendered"] = compare(args.first,args.count,hands(args.hands))
    if args.blur:
        result["small_disk"] = blur(args.first,args.blur)
    print(json.dumps(result,indent=2))
