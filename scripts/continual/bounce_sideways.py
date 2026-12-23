"""Learn a camera tangent during the stroke and steer on the visible rebound.

An offline policy experiment. No access to simulator contacts or time of release.
"""
import numpy as np

from .bounce_chord import coupling, transverse_speed
from .bounce_plumb import descent, transverse


def reading(rows,active,encoders):
    """Use only the observed prefix of the drop, including the first visible rise."""
    line = descent([(t,x) for t,x,_,_ in rows],active)
    if line is None:
        return None
    speed = transverse_speed(rows,line,active)
    if speed is None:
        return None
    motion = coupling(rows,active,transverse(line),encoders)
    if motion is None:
        return None
    # Compare the projected descent with the paddle at rest. Differences
    # cancel an unknown image origin. Scale is local to this view.
    gaps = []
    for stamp,_,blade,shape in rows:
        if blade is None or shape is None or not active-.30<stamp<active:
            continue
        span = np.sqrt(np.linalg.eigvalsh(shape)[-1])
        if 45.<span<150.:
            gaps.append((line[0]*blade[1]+line[1]-blade[0])*.076/span)
    if not gaps:
        return None
    gap = float(np.median(gaps))
    if not np.isfinite(gap) or abs(gap)>.082 or abs(speed)>.48:
        return None
    return dict(axis=motion["axis"].tolist(),gain=motion["gain"],gap=gap,speed=speed,
                pairs=motion["pairs"],residual=motion["residual"])


def correction(result,mode):
    """Resolve a sideways correction into local base, pitch and roll radians."""
    axis = np.asarray(result["axis"])
    speed = result["speed"]
    offset = result["gap"]+.27*speed
    # Use the first flight to counter a transverse launch. The time and
    # impulse scales here are nominal, not measured gravity or restitution.
    angle = np.clip(-(speed+2.5*offset)/2.3,-.066,.066)
    turn = np.clip(-axis[1]*offset/.27,-.085,.085)
    out = np.array([turn,angle*axis[0],angle*axis[1]])
    if mode not in ("roll","reverse","pitch","face","base","both","neutral","refine","partial"):
        raise ValueError("Unknown steering mode")
    if mode in ("roll","reverse","pitch","face","neutral","refine","partial"):
        out[0] = 0.
    if mode in ("roll","reverse","base","both","neutral","refine","partial"):
        out[1] = 0.
    if mode in ("pitch","base","neutral"):
        out[2] = 0.
    if mode=="reverse":
        out *= -1.
    if mode=="partial":
        out *= .5
    return out


class Sideways:
    """One observation-based adjustment per attempt, inside normal step limiting."""
    def __init__(self,projection,samples,marks,outlines,log,clock,mode):
        self.original = projection
        self.samples,self.marks,self.outlines = samples,marks,outlines
        self.log,self.clock,self.mode = log,clock,mode
        self.start = self.last = self.reading = None
        self.correction = np.zeros(3)
        self.applied = 0

    def update(self,now):
        if not self.samples or self.samples[-1]["stamp"]==self.last:
            return
        self.last = self.samples[-1]["stamp"]
        if not 0.<=now-self.last<.095:
            return
        rows = [(s["stamp"],m[1],m[0],self.outlines.get(s["stamp"]))
                for s,m in zip(self.samples,self.marks,strict=True)
                if self.start-.33<s["stamp"]<=now]
        enc = [(x["sampled"],x["q"]) for x in self.log if self.start-.45<x["sampled"]<=now]
        obs = reading(rows,self.start,enc)
        if obs is not None:
            self.correction = correction(obs,self.mode)
            self.reading = dict(obs,time=now,correction=self.correction.tolist())

    def __call__(self,action,offset,stride,weight):
        out = self.original(action,offset,stride,weight)
        now = self.clock()
        if self.start is None:
            self.start = now
        dt = now-self.start
        if .145<dt<.43 and (self.reading is None or self.mode=="refine"):
            self.update(now)
        if self.reading is None or dt>.62:
            return out
        turn,pitch,roll = self.correction
        result = out.copy()
        for i,target in ((0,turn),(4,roll)):
            if target or i==4 and self.mode=="neutral":
                result[i] = np.clip((target-offset[i])/stride[i],-.72,.72)
        if pitch:
            # Reduce joint displacement error gradually, leaving the opening
            # lift and all earlier acknowledgements untouched.
            error = pitch-(offset[1:4]+stride[1:4]*out[1:4]).sum()
            result[1:4] += .20*error/stride[1:4]
        self.applied += 1
        return result


def first_reading(record,mode="roll"):
    """Replay prefixes after hold. Exclude the current unacknowledged exchange."""
    active = record.get("active")
    if active is None or not record.get("table_outlines"):
        return None
    shapes = dict(record["table_outlines"])
    samples,marks,log = [],[],[]
    replay = Sideways(None,samples,marks,shapes,log,None,mode)
    replay.start = active
    for row in record["exchanges"]:
        now = row["sampled"]
        if now-active>=.43:
            break
        if now-active>.145:
            while len(samples)<len(record["samples"]):
                i = len(samples)
                s = record["samples"][i]
                if s["sampled"]>now:
                    break
                samples.append(s)
                marks.append(record["marks"][i])
            replay.update(now)
            if replay.reading is not None:
                return replay.reading
        log.append(row)
    return None


def report(record):
    """Optional summary only. Never replay actions or learn from counterfactuals."""
    cue = first_reading(record)
    if cue is None:
        return None
    return dict(after_release_cue_ms=round(1000*(cue["time"]-record["active"])),
                across_mm_s=round(1000*cue["speed"]),initial_offset_mm=round(1000*cue["gap"]),
                roll_target_deg=round(float(np.rad2deg(cue["correction"][2])),3),
                pitch_roll=np.round(cue["axis"],4).tolist(),pairs=cue["pairs"])
