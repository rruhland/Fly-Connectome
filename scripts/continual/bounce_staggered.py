"""Confirm the strength of an already-triggered lift from offset exposures."""


def staggered(marks,samples,wrist,now):
    """A downward wrist step precedes the clear table view by one frame.

    Never use this to decide release. A blank intermediate table image is
    allowed, but both cameras must independently measure downward movement.
    No reuse of a wrist exposure as a second observation and no extrapolation.
    """
    if len(samples)<3 or len(marks)!=len(samples) or len(wrist)!=len(samples):
        return False
    a,b,c = marks[-3:]
    left,mid,last = wrist[-3:]
    if any(p is None for p in (a[1],a[2],b[2],c[1],left,mid)):
        return False
    t,u,v = (s["stamp"] for s in samples[-3:])
    if not (.015<u-t<.085 and .015<v-u<.085 and v-t<.135 and 0<=now-v<.050
            and left[0]<=left[1]<=now and mid[0]<=mid[1]<=now
            and .015<mid[0]-left[0]<.105 and abs(mid[0]-u)<.032
            and 0<=now-mid[0]<=.075 and mid[0]<v):
        return False
    x,y,r = a[1]
    h,k,s = a[2]
    if not (9<r<55 and 9<s<55 and .65*r<c[1][2]<1.45*r
            and .65*s<b[2][2]<1.40*s and abs(c[1][0]-x)<.56*r
            and abs(b[2][0]-h)<.48*s and .38*s<b[2][1]-k<2.*s
            and 1.*r<c[1][1]-y<4.*r):
        return False
    if b[1] is not None and not (y-.15*r<b[1][1]<c[1][1]-.40*r and abs(b[1][0]-x)<.56*r):
        return False
    if last is None:
        return c[2] is None
    # A newer wrist sighting that reverses the descent invalidates the cue.
    return bool(c[2] is not None and mid[0]<last[0]<=last[1]<=now
                and b[2][1]<c[2][1]<k+4.*s and abs(c[2][0]-h)<.80*s)
