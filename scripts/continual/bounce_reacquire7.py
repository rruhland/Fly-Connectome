"""Reactive optical recovery from measured camera positions at desk frame rates."""
import numpy as np

from .bounce_reacquire import Reacquire


class Reacquire7(Reacquire):
    """Allow one camera period to finish a fresh, centered post-gap pair.

    The last acknowledged target stays in force while waiting. The extension
    cannot start from wrist motion alone or from the pre-gap table position.
    """

    def visible(self,i,now,samples,marks,center,blade):
        s = samples[i]
        face,ball,wrist = marks[i]
        if (s["point"] is None or ball is None
                or not self.since<s["stamp"]<=s["sampled"]<=now
                or not .012<s["point"][2]-center[2]<.35):
            return False
        x,y,r = ball
        if not (.12*blade[2]<r<.5*blade[2] and abs(x-blade[0])<.86*blade[2]):
            return False
        if face is not None:
            return abs(x-face[0])<.86*blade[2] and face[1]-y>2.2*r
        # The rotating blade can blur out. Confirm the high table point
        # against an independently dated wrist sighting in that case.
        timing = self.wrist_times[i] if len(self.wrist_times)==len(samples) else None
        return (wrist is not None and 9<wrist[2]<55 and timing is not None
                and self.since<timing[0]<=timing[1]<=s["sampled"]
                and abs(timing[0]-s["stamp"])<.045 and blade[1]-y>3.5*r)

    def separated(self,samples,marks,blade):
        """Observed near-face approach, one blank and two separated sightings.

        The ball can already be turning when both cameras see it again.
        Require real separation from the *moving* paddle and a wrist rise
        across the blank. A repeated latest wrist frame adds no evidence.
        """
        if len(samples)<4 or len(self.wrist_times)!=len(samples):
            return False
        old,gap,a,b = samples[-4:]
        if (old["point"] is None or gap["point"] is not None or
                not old["sampled"]<self.since<=gap["sampled"] or
                not .015<=gap["stamp"]-old["stamp"]<=.075 or
                not .015<=a["stamp"]-gap["stamp"]<=.075 or
                min(a["point"][2],b["point"][2])-old["point"][2]<.020):
            return False
        face,ball,_ = marks[-4]
        if (face is None or ball is None or abs(face[0]-ball[0])>.70*blade[2]
                or not 0.<face[1]-ball[1]<2.6*ball[2]):
            return False
        for current,m,_ in marks[-2:]:
            if (current is None or abs(current[0]-m[0])>.70*blade[2]
                    or abs(m[0]-ball[0])>1.6*ball[2]
                    or current[1]-m[1]<face[1]-ball[1]+.8*ball[2]):
                return False
        times = self.wrist_times[-3:-1]
        before,after = (m[2] for m in marks[-3:-1])
        if any(t is None or not t[0]<=t[1]<=s["sampled"] or abs(t[0]-s["stamp"])>.035
               for t,s in zip(times,(gap,a))):
            return False
        return (before is not None and after is not None
                and .015<times[1][0]-times[0][0]<.125
                and 9<before[2]<55 and .55<after[2]/before[2]<1.85
                and abs(before[0]-after[0])<1.2*after[2]
                and before[1]-after[1]>.65*after[2])

    def regain(self,now,samples,marks,center,blade):
        if self.since is None or self.wrist_times is None:
            return super().regain(now,samples,marks,center,blade)
        elapsed = now-self.since
        if elapsed>.210:
            return None
        # Allow a 75 ms camera period plus processing jitter while holding.
        # The *action* still needs a new mark no more than 65 ms old.
        seen = (len(samples)>=2 and len(samples)==len(marks)
                and 0<=now-samples[-1]["stamp"]<=.09
                and self.visible(-1,now,samples,marks,center,blade))
        if (seen and now-samples[-1]["stamp"]<=.065
                and self.visible(-2,now,samples,marks,center,blade)):
            a,b = samples[-2:]
            left,right = marks[-2][1],marks[-1][1]
            dt = b["stamp"]-a["stamp"]
            paired = (marks[-2][0] is not None or marks[-1][0] is not None
                      or self.wrist_times[-2][0]<self.wrist_times[-1][0])
            if (paired and .015<=dt<=.075 and a["sampled"]<=b["sampled"]
                    and abs(left[0]-right[0])<.48*blade[2] and .60<right[2]/left[2]<1.65):
                p,q = np.asarray(a["point"]),np.asarray(b["point"])
                v = (q-p)/dt
                # Use the observed interval velocity even at a wrist-confirmed
                # turn. Do not advance it using an assumed gravity.
                if ((q[2]-p[2]>.009 and .15<v[2]<3.)
                        or (abs(v[2])<.55 and (self.apex(now,samples,marks,blade)
                                               or self.separated(samples,marks,blade)))):
                    self.since = None
                    self.resumed.append(now)
                    return q,v
        single = seen and (samples[-2]["point"] is None or samples[-2]["stamp"]<=self.since)
        if elapsed<=.120 or (single and elapsed<=.180):
            # The second point may arrive on the next 20 Hz exposure.
            # Never move the gap origin forward on a repeated read.
            self.holds.append(now)
            return False
        return None
