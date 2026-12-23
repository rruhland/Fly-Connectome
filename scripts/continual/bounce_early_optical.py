"""Offline early onset from a real paired mark and recorded grip separation."""
from .bounce_measured import GuardedGap


def wrist_descent(t,rest,prior_clock,clock,prior,wrist):
    """Measured displacement for offline review, including a blank table view."""
    if any(x is None for x in (rest,prior_clock,clock,prior,wrist)):
        return None
    when,_,_,_,_,(u,v,r) = rest
    if (.015<clock[0]-prior_clock[0]<.105 and abs(clock[0]-t)<.032
            and 0.<t-when<.12 and abs(wrist[0]-u)<.48*r and .65*r<wrist[2]<1.4*r
            and wrist[1]-v>.38*r and wrist[1]-prior[1]>.30*r):
        return float((wrist[1]-v)/r)
    return None


def witnesses(window,anchors):
    """Measure hand motion around the table hold after the attempt has ended.

    Wrist radii are a scale for testing the finger patches only. No table
    coordinate is filled in, and unknown support stays unknown.
    """
    from .bounce_grip import evidence,motion
    from .bounce_smear import fingers,patch
    frames = {}
    result = []
    prev = clock = None
    for (frame,_,_,wt,_,(mark,wrist)),rest in zip(window,anchors,strict=True):
        t = frame[0]
        frames[t] = frame
        down = wrist_descent(t,rest,clock,wt,prev,wrist)
        prev,clock = wrist,wt
        if down is None:
            continue
        when,x,y,r,_,_ = rest
        support = veto = None
        if down<3.5 and when in frames:
            before = patch(frames[when],x,y,r)
            after = patch(frame,x,y,r)
            if before is not None and after is not None:
                support = fingers(before,after,down)
                veto = motion(dict(down=down,**evidence(before,after,down,1.75)))
        result.append(dict(stamp=t,source=when,wrist_stamp=wt[0],wrist_down=down,
                           table_down=None if mark is None else float((mark[1]-y)/r),
                           fingers=support,veto=veto))
    return result


def early(track,t,previous,prior_wrist,mark,wrist,*,mode="compact"):
    """Read only the latest accepted Grip evidence, including distinct clocks."""
    if mode not in ("pair","step","compact"):
        raise ValueError("Unknown early optical mode")
    if (track.released or track.pair is None or track.rest is None or
            not track.gaps or track.gaps[-1][0]!=t or track.gaps[-1][-1]!="separate"
            or previous is None or prior_wrist is None or mark is None or wrist is None
            or len(track.timing)<2 or track.timing[-2] is None or track.timing[-1] is None):
        return False
    when,stamp,wt,dy,dw = track.pair
    _,x,y,r,_,(_,_,a) = track.rest
    if (stamp!=t or track.timing[-1][0]!=wt or not .015<wt-track.timing[-2][0]<.095
            or abs(wt-t)>.025 or previous[0]!=when):
        return False
    if mode=="pair":
        return True
    # Compare the latest movement to the immediately preceding exposure.
    # A slow drift away from the median hold is insufficient on its own.
    step = (mark[1]-previous[2])/r
    if (step<.35 or abs(previous[2]-y)>.16*r or abs(mark[0]-x)>.30*r
            or dy<.38 or .020*step<.15*(t-when) or dw<.14
            or wrist[1]-prior_wrist[1]<.05*a):
        return False
    # Test whether a smaller measured outline helps discriminate hand motion.
    # It does not by itself establish separation or true depth.
    return mode=="step" or .76*r<mark[2]<.94*r


class EarlyOptical(GuardedGap):
    """Keep the entire GuardedGap path and add just one optical onset test."""
    def __init__(self,*args,mode="compact",**kwargs):
        super().__init__(*args,**kwargs)
        self.mode = mode
        self.prior_wrist = None

    def observe(self,t,mark,wrist,blade):
        prev,last = self.previous,self.prior_wrist
        self.prior_wrist = wrist
        result = super().observe(t,mark,wrist,blade)
        if early(self,t,prev,last,mark,wrist,mode=self.mode):
            self.released,self.cue = True,"optical"
            self.pair = None
            return float((self.blade[1]-mark[1])*.020/self.radius-.026)
        return result
