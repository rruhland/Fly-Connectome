"""Wait on the last target for a measured rising pair after an optical gap."""
import numpy as np


class Reacquire:
    def __init__(self,*,wrist_times=None):
        self.since = None
        self.holds = []
        self.resumed = []
        self.wrist_times = wrist_times

    def apex(self,now,samples,marks,blade):
        """Confirm a turn while the table was blind, using three real wrist images."""
        if self.wrist_times is None or len(self.wrist_times)!=len(samples) or len(samples)<3:
            return False
        times = self.wrist_times[-3:]
        if any(t is None or not self.since<=t[0]<=t[1]<=now or
               abs(t[0]-s["stamp"])>.035 for t,s in zip(times,samples[-3:])):
            return False
        if not all(.015<b[0]-a[0]<.076 for a,b in zip(times,times[1:])):
            return False
        wrist = [m[2] for m in marks[-3:]]
        if any(w is None or not 9<w[2]<55 for w in wrist):
            return False
        x,y,r = wrist[1]
        if any(abs(w[0]-x)>.85*r or not .50*r<w[2]<1.8*r for w in wrist):
            return False
        if min(wrist[0][1],wrist[2][1])-y<.55*r:
            return False
        # A rising paddle alone can produce an apparent rise in the table
        # image. Require separation from the moving face in both frames.
        for face,ball,_ in marks[-2:]:
            if (face is None or ball is None or abs(face[0]-ball[0])>.7*blade[2]
                    or face[1]-ball[1]<2.2*ball[2]):
                return False
        return True

    def regain(self,now,samples,marks,center,blade):
        """Return measured position and velocity, never a guessed impact."""
        if self.since is None:
            self.since = now
        elapsed = now-self.since
        if elapsed>(.155 if self.wrist_times is not None else .12):
            return None
        if len(samples)>=2 and len(marks)==len(samples):
            a,b = samples[-2:]
            dt = b["stamp"]-a["stamp"]
            if (a["point"] is not None and b["point"] is not None
                    and a["sampled"]>self.since and b["sampled"]<=now
                    and .015<=dt<=.075 and 0<=now-b["stamp"]<=.065
                    and all(m[1] is not None and abs(m[1][0]-blade[0])<.86*blade[2]
                            for m in marks[-2:])):
                p,q = np.asarray(a["point"]),np.asarray(b["point"])
                v = (q-p)/dt
                rising = q[2]-p[2]>.009 and .15<v[2]<3.
                if not rising and abs(v[2])<.55 and self.apex(now,samples,marks,blade):
                    # Convert the measured mean velocity to end-of-frame
                    # velocity only on this short, observed post-rise arc.
                    v[2] -= 4.905*dt
                    rising = True
                if .012<q[2]-center[2]<.35 and rising:
                    self.since = None
                    self.resumed.append(now)
                    return q,v
        if elapsed>.12:
            return None
        self.holds.append(now)
        return False
