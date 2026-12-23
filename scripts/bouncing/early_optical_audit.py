"""Evaluate a measured onset supplement without opening motor or camera devices."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.continual.bounce_early_optical import early,wrist_descent
from scripts.continual.bounce_measured import GuardedGap
from scripts.continual.bounce_opening import descending
from scripts.continual.bounce_scene import IDENTITY
from scripts.continual.bounce_sighting_blur import small_recovery
from scripts.continual.bounce_staggered import staggered
from .desk import DeskFrames

MODES = ("pair","step","compact")
FALL = ("fall","open","follow")
HELD = ("dash","brake","plunge","fast","slow","hold","tremor","lurch","ease")


def onset(track,rows,witnesses=None):
    """One shared detector is equivalent through the first different decision."""
    out = {}
    last = None
    samples,marks = [],[]
    for t,now,face,mark,wrist,wt,frame in rows:
        samples.append(dict(stamp=t))
        marks.append((face,mark,wrist))
        track.timing.append(wt)
        if frame is not None:
            track.frame = t,cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),IDENTITY
            track.color = frame
        if witnesses is not None and last is not None:
            down = wrist_descent(t,track.rest,track.timing[-2],wt,last,wrist)
            if down is not None:
                witnesses.append((now,t,down,mark is None))
        prev = track.previous
        track.observe(t,mark,wrist,face)
        if track.released:
            out["current"] = now
            if descending(marks,samples,track.timing,now,relative=True):
                out["simultaneous"] = now
            elif staggered(marks,samples,track.timing,now):
                out["staggered"] = now
            break
        for mode in MODES:
            if early(track,t,prev,last,mark,wrist,mode=mode):
                out.setdefault(mode,now)
        last = wrist
    return out


def logged(data):
    waiting = data.get("profile")=="wait1"
    frames = DeskFrames(data["blade"] if waiting else data["survey"]["blade"],0.)
    frames.use_pause()
    context = data if waiting else data["onset"]
    frames.restore_context(context)
    if waiting:
        rows = ((r["stamp"],r["sampled"],*r["marks"],r["wrist"],None)
                for r in data["rows"])
    else:
        rows = ((s["stamp"],s["sampled"],*m,w,None)
                for s,m,w in zip(data["samples"],data["marks"],data["onset"]["wrist"],strict=True))
    witnesses = []
    times = onset(frames.track,rows,witnesses)
    if not waiting and times.get("current")!=data["active"]:
        raise ValueError("Prior release did not replay")
    result = (dict(times=times,wrist_opportunities=len(witnesses)) if waiting else
              {k:round((data["active"]-times[k])*1000,2) for k in MODES if k in times})
    if not waiting:
        result["lift_confirmation"] = next((k for k in ("simultaneous","staggered") if k in times),None)
    proofs = {row[0] for row in context.get("gap_grip",())}
    patches = {row["stamp"]:row for row in context.get("wrist_witnesses",())}
    for now,t,down,blank in witnesses:
        if t in proofs or (not waiting and now>=data["active"]):
            continue
        row = dict(ms=None if waiting else round((data["active"]-now)*1000,2),
                   down_radii=round(down,2),table_blank=blank)
        if t in patches:
            patch = patches[t]
            row.update(fingers=patch["fingers"],veto=patch["veto"])
            result.setdefault("reviewed_wrist",[]).append(row)
        else:
            result.setdefault("unverified_wrist",[]).append(row)
    return result


def logs(folder):
    advances = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_bytes())
        if data.get("wrist_relay",{}).get("profile")=="react1" and not data["summary"]["demo"]:
            advances[path.name] = logged(data)
    return advances


def render(seed,case,patches,*,offset=False):
    from scripts.continual.bounce_rim import rim_face
    from .carry_audit import exposures,displacement
    from .exposure_score import Exposure
    from .plate_score import BODIES
    from .ready_views import PersistentStreak
    rng = np.random.default_rng(seed)
    cam = Exposure(BODIES["bright" if seed%2 else "room"],rng,face=rim_face)
    cam.ball_r = 12+(seed//2)%4
    cam.scale = cam.ball_r/.020
    cam.r = 3.8*cam.ball_r
    reference = np.r_[cam.origin,cam.r]
    tracker = PersistentStreak()
    def rows():
        sequence = exposures(cam,rng,seed,case,patches)
        for i,(t,frame,mark,wrist,blade) in enumerate(sequence):
            tracker.locate(t,frame)
            if mark is None:
                mark = small_recovery(tracker,t,frame)
            if not offset:
                yield t,t,blade,mark,wrist,[t,t],frame
                continue
            # A wrist exposure spanning less blur can lead the table view.
            # Keep its public timestamp, then mask one in four detections
            # and one table sighting in seven. No event labels in the mask.
            phase = .014 if seed%2 else .022
            def mean(dt):
                return np.mean([displacement(case,t+s+dt) for s in np.linspace(-cam.shutter,0.,9)])
            wrist[1] += 1000*(mean(phase)-mean(0.))
            host = t+cam.body.delay
            wt = [host,host+.007]
            if (i+seed)%4==0:
                wrist = wt = None
            if (i+seed)%7==0:
                mark = None
            yield host,host+.012,blade,mark,wrist,wt,frame
    return onset(GuardedGap(reference,timing=[]),rows())


def panel(first,count,patches,*,offset=False):
    result = {}
    for group,cases in (("held",HELD),("falls",FALL)):
        tally = result[group] = Counter()
        for case in cases:
            for seed in range(first,first+count):
                times = render(seed,case,patches,offset=offset)
                tally["n"] += 1
                if "current" in times:
                    tally["current"] += 1
                for k in ("simultaneous","staggered"):
                    if k in times:
                        tally[k] += 1
                for k in MODES:
                    if k in times:
                        kind = "new" if "current" not in times else "earlier"
                        tally[k+"_"+kind] += 1
                        if times[k]<0:
                            tally[k+"_premature"] += 1
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path("runs/ready/drops"))
    parser.add_argument("--waiting",type=Path)
    parser.add_argument("--hands",type=Path)
    parser.add_argument("--first",type=int,default=273100)
    parser.add_argument("--count",type=int,default=0)
    parser.add_argument("--offset",action="store_true",help="Exercise exposure skew and missing marks")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = dict(advances_ms=logs(args.folder))
    if args.waiting:
        result["waiting"] = logged(json.loads(args.waiting.read_bytes()))
    if args.count:
        from .grip_pixels import hands
        result["rendered"] = panel(args.first,args.count,hands(args.hands),offset=args.offset)
    print(json.dumps(result,indent=2))
