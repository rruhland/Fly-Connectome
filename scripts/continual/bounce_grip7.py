"""Share hand attachment evidence across release paths on a single held pose."""

from .bounce_measured import GuardedGap


def coupled(row):
    """Both texture and finger outlines followed at least half the ball shift."""
    return all(row[key] is not None and row[key]>=.5*row["down"]
               for key in ("texture","outline"))


def switched_track(samples,rest,t,mark):
    """Two consecutive marks outside the held column, followed by a lateral jump."""
    if len(samples)<2:
        return False
    when,x,_,r,*_ = rest
    a,u,*_ = samples[-2]
    b,v,*_ = samples[-1]
    # Use Pause's own horizontal tolerance. One localization glitch or
    # a missing observation does not establish a separate moving track.
    return (when<a<b<t and .015<b-a<=.080 and .015<t-b<=.080
            and min(abs(u[0]-x),abs(v[0]-x))>.56*r and (u[0]-x)*(v[0]-x)>0.
            and abs(mark[0]-v[0])>.56*r)


def descending(previous,current,rest):
    """Return None if there are no comparable readings and False for slow motion."""
    if previous is None or current is None:
        return None
    t,mark,wt,wrist = current
    old,prior,last,other = previous
    dt,dw = t-old,wt-last
    _,x,_,r,_,(u,_,a) = rest
    # Check actual motion on the latest interval, using the same 20 mm
    # radius convention as Pause. A reused wrist image cannot clear a veto.
    if not (.015<dt<=.080 and .015<dw<=.080
            and abs(mark[0]-x)<.60*r and abs(wrist[0]-u)<.75*a
            and .62*a<wrist[2]<1.5*a and .62*a<other[2]<1.5*a):
        return None
    return (.23*dt<.020*(mark[1]-prior[1])/r<3.5*dt
            and .195*dw<.020*(wrist[1]-other[1])/a<3.5*dw)


class GuardedGrip(GuardedGap):
    """Only challenge a new release. Use the original public grip and gap logs."""

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.paired_frame = None

    def observe(self,t,mark,wrist,blade):
        if self.released:
            return super().observe(t,mark,wrist,blade)
        previous,rest = self.paired_frame,self.rest
        wt = self.wrist_stamp()
        current = None
        if (mark is not None and wrist is not None and wt is not None and abs(wt-t)<=.05):
            current = self.paired_frame = t,tuple(mark),wt,tuple(wrist)
        value = super().observe(t,mark,wrist,blade)
        if not self.released or rest is None or self.cue not in ("table","paired","edge"):
            return value

        # A slow, hand-carried descent can first arm the wrist fallback,
        # then cross the ordinary table threshold on the next exposure.
        # Only consider evidence from this exact pause. Ignore stale votes
        # and allow the usual two-view departure without a frame of delay.
        gap = self.gaps[-1] if self.gaps else None
        attached = (gap is not None and gap[1]==rest[0] and 0.<t-gap[0]<=.080
                    and gap[-1]=="attached")
        row = self.observations[-1] if self.observations else None
        # Weak co-motion alone cannot veto a paired departure or a missing
        # wrist. Require a measured disagreement with the ordinary table cue.
        partial = self.cue=="table" and row is not None and row["stamp"]==t and coupled(row)
        if switched_track(self.samples,rest,t,mark):
            reason = "track switch"
        elif attached or partial:
            movement = descending(previous,current,rest)
            if movement or (movement is None and not attached):
                return value
            reason = "prior attachment" if attached else "partial attachment"
        else:
            return value
        self.vetoes.append((t,reason,float((mark[1]-rest[2])/rest[3])))
        self.released = False
        self.pair = self.paired_frame = None
        return self.reject(t)
