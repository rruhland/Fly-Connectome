"""One optional preview adjustment when only the table sees a held ball."""
from statistics import median


class Sightline:
    """At most one suggestion in the current waiting window. No motion output."""
    def __init__(self,ring,blade,*,radii=2.75):
        self.ring = ring
        self.blade = blade
        self.radii = radii
        self.changed = None
        self.done = ring is None
        self.consumed = 0

    def update(self,samples,marks,locked):
        if self.done or locked:
            self.done = True
            return False
        if self.consumed==len(samples):
            return False
        start,self.consumed = self.consumed,len(samples)
        # Do not guide a downward move after a previous wrist sighting.
        if any(m[2] is not None for m in marks[start:]):
            self.done = True
            return False
        rows = [(s["stamp"],m[1],m[2]) for s,m in zip(samples[-16:],marks[-16:],strict=True)]
        target = lower_ring(self.ring,self.blade,rows,radii=self.radii)
        if target is None:
            return False
        self.changed = dict(sampled=samples[-1]["sampled"],before=list(self.ring),after=list(target))
        self.ring = target
        self.done = True
        return True


def lower_ring(ring,blade,rows,*,radii=2.75):
    """Rows contain host stamp, table mark and paired wrist mark in time order.

    Use only a stationary table track. No inferred mark enters the controller.
    """
    if ring is None or len(rows)<4:
        return None
    latest = rows[-1][0]
    recent = [row for row in rows if latest-.36<=row[0]<=latest]
    if any(wrist is not None for _,_,wrist in recent):
        return None
    seen = [(t,ball) for t,ball,_ in recent if ball is not None]
    if (len(seen)<4 or latest-seen[-1][0]>.07 or seen[-1][0]-seen[0][0]<.24
            or any(b[0]-a[0]>.14 for a,b in zip(seen,seen[1:]))):
        return None
    x,y,r = (median(ball[j] for _,ball in seen) for j in range(3))
    u,v,a = ring
    if (not .65*a<r<1.45*a or abs(x-u)>1.15*r or abs(y-v)>2.6*r or
            any(abs(ball[0]-x)>.40*r or abs(ball[1]-y)>.32*r or
                abs(ball[2]-r)>.22*r for _,ball in seen)):
        return None
    # Keep room above contact and make a visible change in the suggestion.
    target = min(y+radii*r,blade[1]-8.3*r)
    if target<max(y+.9*r,v+.45*r):
        return None
    return u,target,r
