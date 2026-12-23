"""Scale a learner's opening lift only on a simultaneous two-view descent."""
import numpy as np

from .bounce_pitch import PITCH


def descending(marks,samples,wrist,now,*,relative=False):
    """Confirm an existing release, without waiting for a second table tick.

    Two adjacent table images can pair with wrist images two exposures
    apart. Check each clock independently. Repeated images do not confirm
    motion. With an angled grip use the wrist displacement in local ball
    radii, retaining a downward component and the table's vertical cue.
    """
    if len(marks)<2 or len(marks)!=len(samples) or len(marks)!=len(wrist):
        return False
    if any(t is None or t[1]>now for t in wrist[-2:]):
        return False
    for i,times in ((1,[s["stamp"] for s in samples[-2:]]),(2,[t[0] for t in wrist[-2:]])):
        interval = .11 if relative and i==2 else .09
        if not (.015<=times[1]-times[0]<=interval and 0<=now-times[1]<=.075):
            return False
        a,b = marks[-2][i],marks[-1][i]
        if a is None or b is None or not (9<a[2]<55 and .6*a[2]<b[2]<1.6*a[2]):
            return False
        if relative:
            dx,dy = (b[0]-a[0])/a[2],(b[1]-a[1])/a[2]
            if i==1 and not (.40<dy<4. and abs(dx)<1.5):
                return False
            if i==2 and not (.25<dy and abs(dx)<1.75*dy and .50<np.hypot(dx,dy)<4.):
                return False
        elif not (.5*a[2]<b[1]-a[1]<4*a[2] and abs(b[0]-a[0])<1.5*a[2]):
            return False
    return True


def drive(action,stride,vertical):
    """Only enlarge existing upward increments, leaving pan and roll alone."""
    out = action.copy()
    pitch = action[PITCH]
    limit = np.minimum(.8,np.deg2rad(3.)/stride[PITCH])
    out[PITCH] = np.where((vertical<0.) & (pitch<0.),np.maximum(-limit,2*pitch),pitch)
    return out
