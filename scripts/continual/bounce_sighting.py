"""Check for a brief paired departure between a stationary hold and a blur."""
from math import sqrt

from .bounce_carry import evidence
from .bounce_grip import Grip
from .bounce_smear import fingers, patch


def paired(blade,rest,previous,t,mark,wrist,face,timing):
    """Return table displacement in radii if two apparent release clocks agree.

    Use the local held radius in each view. The wrist clock can run ahead
    of the table camera or lag it. No velocity or position is imputed.
    """
    if (rest is None or previous is None or face is None or mark is None
            or wrist is None or timing is None or len(timing)<2
            or timing[-1] is None or timing[-2] is None):
        return None
    when,x,y,r,by,(u,v,a) = rest
    stamp = timing[-1][0]
    if not (.015<=stamp-timing[-2][0]<=.110 and abs(stamp-t)<=.030
            and .015<=t-previous[0]<=.075 and previous[0]==when
            and abs(previous[2]-y)<.22*r and abs(mark[0]-x)<.38*r
            and abs(wrist[0]-u)<.42*a and .76<mark[2]/r<1.3
            and .62<wrist[2]/a<1.35 and blade[1]-mark[1]>4*r):
        return None
    down = (mark[1]-y)/r
    arm = (wrist[1]-v)/a
    shift = (face[1]-by)/r
    if not (.25<down<.90 and .22<arm<1.8 and abs(shift)<.16
            and down-shift>.22 and mark[1]-previous[2]>.22*r):
        return None
    # A 40 mm sphere falling from rest travels 1 radius in ~64 ms.
    # This is a consistency test, not a replacement ball observation.
    start = t-sqrt(.040*down/9.81)
    other = stamp-sqrt(.040*arm/9.81)
    if abs(start-other)<=.018:
        return float(down)
    return None


class Sighting(Grip):
    """Supplement Grip only when a motion patch supports separating fingers.

    Keep the regular paired cue so both of Grip's attachment checks run.
    Save the extra image evidence independently of the decision. Older
    records must still use the original Grip without this supplement.
    """
    def __init__(self,blade,*,sightings=None,**options):
        super().__init__(blade,**options)
        if (sightings is None)!=(self.saved is None) or (
                sightings is not None and not isinstance(sightings,list)):
            raise ValueError("Expected complete sighting history")
        self.proofs = sightings
        self.sightings = []
        self.image = None

    def observe(self,t,mark,wrist,blade):
        self.image = self.frame
        try:
            return super().observe(t,mark,wrist,blade)
        finally:
            self.image = None

    def departure(self,t,prev,mark,wrist,blade):
        normal = super().departure(t,prev,mark,wrist,blade)
        if normal is not None:
            return normal
        down = paired(self.blade,self.rest,prev,t,mark,wrist,blade,self.timing)
        if down is None:
            return None
        when,x,y,r,*_ = self.rest
        index = len(self.sightings)
        key = [t,when,self.timing[-1][0]]
        if self.proofs is not None:
            row = self.proofs[index] if index<len(self.proofs) else None
            if (not isinstance(row,list) or len(row)!=7 or row[:3]!=key
                    or row[-1] not in (None,"attached","separate")
                    or any(type(v) not in (int,float) or not -1.<=v<=1. for v in row[3:5])
                    or type(row[5]) not in (int,float) or not 0.<=row[5]<=128.):
                raise ValueError("Sighting does not match camera history")
            fixed,moving,contrast,support = row[3:]
        else:
            current = self.image if self.image is not None and self.image[0]==t else None
            support = fingers(self.grip,patch(current,x,y,r),down)
            check = evidence(self.held,current,mark) if current and self.held else None
            fixed,moving,contrast = ((check["fixed"],check["moving"],check["contrast"])
                                     if check else (0.,0.,0.))
        self.sightings.append([*key,fixed,moving,contrast,support])
        # A slow hand can follow the ball while the background stays fixed.
        # Check that the larger band above it agrees with the fingertip patch.
        if support=="separate" and contrast>=6. and fixed>=.96 and fixed-moving>=.02:
            return "paired"
        return None

    def verify(self):
        super().verify()
        if self.proofs is not None and self.sightings!=self.proofs:
            raise ValueError("Unused sighting evidence")
