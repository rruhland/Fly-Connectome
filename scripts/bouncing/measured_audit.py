"""Compare Grip and GapGrip on the same rendered and missing observations.

Natural images are scored once, then separately with the second or third
table frame after onset hidden. The masks reuse scenes and are not independent.
An earlier activation on a non-drop is a regression even when totals match.
The waiting trace lacks pixels, so it can only test the kinematic gates.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.continual.bounce_grip import Grip,evidence,motion
from scripts.continual.bounce_carry import evidence as context
from scripts.continual.bounce_measured import GapGrip,GuardedGap
from scripts.continual.bounce_scene import IDENTITY
from scripts.continual.bounce_smear import patch,fingers
from scripts.continual.bounce_sighting_blur import small_recovery
from .carry_audit import displacement,exposures

FALL = ("fall","open","follow")
NEGATIVE = ("dash","brake","plunge","fast","slow","tremor","hold","lurch","ease")


class Check(GapGrip):
    """Apply restrictions only to the extra release on a table blank.

    Raw uses only the original gap logic. Veto checks the last clear
    image for moving fingers. Slow also restricts initial wrist motion
    and the following displacement. Separate adds a positive first
    separation requirement. Dual uses slow with both images available
    and neither supporting attachment. Fixed also requires strong
    stationary correlation in a larger region at the gap.
    """
    def __init__(self,*args,mode,**kwargs):
        super().__init__(*args,**kwargs)
        self.mode = mode
        self.support = None

    def observe(self,t,mark,wrist,blade):
        ref,image,rest = self.grip,self.frame,self.rest
        prior = self.pair
        if prior is not None and self.mode!="raw":
            first = prior[4]
            if self.support=="attached" or self.mode=="separate" and self.support!="separate":
                self.pair = None
            if self.mode in ("slow","separate","dual","fixed"):
                if (len(self.timing)<3 or self.timing[-3] is None
                        or prior[2]-self.timing[-3][0]<=0.
                        or .020*first>.14*(prior[2]-self.timing[-3][0])
                        or wrist is None or rest is None
                        or (wrist[1]-rest[5][1])/rest[5][2]-first<1.):
                    self.pair = None
            if self.mode in ("dual","fixed") and self.pair and mark is None:
                current = patch(image,*rest[1:4])
                dw = (wrist[1]-rest[5][1])/rest[5][2]
                if (self.support is None or ref is None or current is None or not .92<dw<3.6
                        or motion(dict(down=dw,**evidence(ref,current,dw,self.contrast))) is not None):
                    self.pair = None
                elif self.mode=="fixed":
                    x,y,r = rest[1:4]
                    proof = context(self.held,image,(x,y+r*dw,r)) if self.held else None
                    if not proof or proof["fixed"]<.96 or proof["fixed"]-proof["moving"]<.08:
                        self.pair = None
        result = super().observe(t,mark,wrist,blade)
        self.support = None
        if self.mode!="raw" and self.pair is not None and image is not None:
            current = patch(image,*rest[1:4])
            down = self.pair[3]
            if ref is not None and current is not None:
                row = dict(down=down,**evidence(ref,current,down,self.contrast))
                self.support = ("attached" if motion(row) is not None else fingers(ref,current,down) or "unclear")
        return result


def detectors(reference,timing):
    return dict(prior=Grip(reference,timing=timing),guarded=GuardedGap(reference,timing=timing),
                **{mode:Check(reference,timing=timing,mode=mode)
                   for mode in ("raw","veto","slow","separate","dual","fixed")})


def run(reference,rows,blank=None):
    timing = []
    group = detectors(reference,timing)
    times = dict.fromkeys(group)
    for t,index,frame,gray,mark,wrist,face,wt in rows:
        timing.append(wt)
        for key,detector in group.items():
            if detector.released:
                continue
            if frame is not None:
                detector.frame = t,gray,IDENTITY
                detector.color = frame
            detector.observe(t,None if index==blank else mark,wrist,face)
            if detector.released:
                times[key] = t
    return times


def accumulate(stats,times):
    prior = times["prior"]
    stats["trials"] += 1
    for mode,t in times.items():
        if t is not None:
            stats[mode] += 1
            if prior is None:
                stats[mode+"_new"] += 1
            elif t<prior:
                stats[mode+"_advanced"] += 1
        if prior is not None and (t is None or t>prior):
            stats[mode+"_delayed"] += 1


def ideal():
    """Remove the second table sample after motion onset, no image support."""
    result = {}
    for case in (*NEGATIVE,"fall"):
        stats = result[case] = Counter()
        for fps in (20,30):
            for phase in np.linspace(0.,.96,25):
                rows = []
                for i in range(-8,2):
                    t = (i+phase)/fps
                    dy = displacement(case,t)/.020
                    rows.append((t,i,None,None,[387.,256.+dy*14,14.],[311.,56.+dy*27,27.],
                                 [380.,358.],[t,t]))
                accumulate(stats,run([380.,358.,56.],rows,blank=1))
    return result


def pixels(seed,case,patches,*,small):
    from scripts.continual.bounce_rim import rim_face
    from .exposure_score import Exposure
    from .plate_score import BODIES
    from .ready_views import PersistentStreak
    rng = np.random.default_rng(seed)
    cam = Exposure(BODIES["bright" if seed%2 else "room"],rng,face=rim_face)
    if cam.reference is None:
        return None
    if small:
        cam.ball_r = 12+(seed//2)%4
        cam.scale = cam.ball_r/.020
        cam.r = 3.8*cam.ball_r
        cam.reference = np.r_[cam.origin,cam.r]
    rows = []
    tracker = PersistentStreak()
    for t,frame,mark,wrist,face in exposures(cam,rng,seed,case,patches):
        if small:
            tracker.locate(t,frame)
            if mark is None:
                mark = small_recovery(tracker,t,frame)
        index = int(np.floor(t*cam.body.fps))
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        rows.append((t,index,frame,gray,mark,wrist,face,[t,t]))
    return {k:run(cam.reference,rows,blank=blank)
            for k,blank in (("natural",None),("hide_1",1),("hide_2",2))}


def compare(first,count,patches,small,cases):
    scores = {}
    for case in cases:
        group = scores[case] = {}
        for seed in range(first,first+count):
            result = pixels(seed,case,patches,small=small)
            if result is not None:
                for key,times in result.items():
                    accumulate(group.setdefault(key,Counter()),times)
    return scores


def wait(path):
    data = json.loads(path.read_bytes())
    rows = []
    for i,row in enumerate(data["rows"]):
        face,mark,wrist = row["marks"]
        rows.append((row["stamp"],i,None,None,mark,wrist,face,row["wrist"]))
    return run(data["blade"],rows)


def totals(results):
    """Hide the same table exposure on all comparators, counting timings per mask."""
    out = {}
    for name,cases in (("falls",FALL),("non_drops",NEGATIVE)):
        group = out[name] = {}
        for case in cases:
            for mask,scores in results.get(case,{}).items():
                group.setdefault(mask,Counter()).update(scores)
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first",type=int,default=267100)
    parser.add_argument("--count",type=int,default=0)
    parser.add_argument("--small",action="store_true")
    parser.add_argument("--detail",action="store_true")
    parser.add_argument("--hands",type=Path)
    parser.add_argument("--cases",nargs="+",choices=(*NEGATIVE,*FALL),default=(*NEGATIVE,*FALL))
    parser.add_argument("--waiting",type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = dict(ideal=ideal())
    if args.waiting:
        result["waiting"] = wait(args.waiting)
    if args.count:
        from .grip_pixels import hands
        cases = compare(args.first,args.count,hands(args.hands),args.small,args.cases)
        result["rendered"] = totals(cases)
        if args.detail:
            result["cases"] = cases
    print(json.dumps(result,indent=2))
