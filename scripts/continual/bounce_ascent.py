"""Recognize a return from recent measured camera pairs during an active flight."""
from .bounce_reuse import Reuse


def upswing(marks,times,now,start,wrist,*,previous=False):
    """Test normalized rise in one stream. Do not count a duplicated wrist frame."""
    if len(times)!=len(marks):
        return False
    last = None
    stop = len(marks)-int(previous)
    for i in range(stop-1,max(-1,stop-6),-1):
        x = marks[i][2 if wrist else 1]
        if x is None:
            continue
        if wrist and (times[i] is None or times[i][1]>now):
            continue
        t = times[i][0] if wrist else times[i]["stamp"]
        if t<start or t>now or not 9.<x[2]<55.:
            continue
        if last is None:
            if now-t>.10:
                return False
            last = t,x
            continue
        dt = last[0]-t
        if dt<.015:
            continue
        y = last[1]
        r = (x[2]+y[2])*.5
        shift = (x[1]-y[1])/r
        return (dt<=.105 and .65<x[2]/y[2]<1.55 and abs(x[0]-y[0])<1.75*r
                and .55<shift<125.*dt)
    return False


class Ascent(Reuse):
    """Supplement the table player's rise cue without inserting a camera sample."""
    def __init__(self,window,follow,center,clock,marks,times):
        super().__init__(window,follow,center,clock)
        self.marks,self.times = marks,times
        self.confirmed = None
        self.extra = []

    def observed(self,now):
        return (upswing(self.marks,self.follow.samples,now,self.start_time,False) or
                upswing(self.marks,self.times,now,self.start_time,True))

    def supplemental(self):
        """Opening steps actually reused before the player's ordinary rise cue."""
        return [ms for ms in self.reused if ms in self.extra]

    def ascent(self):
        if self.follow.seen:
            return True
        now = self.clock()
        if self.confirmed is None and self.observed(now):
            self.confirmed = now
        if self.confirmed is None or now-self.confirmed>.15:
            return False
        self.extra.append(round(1000*(now-self.start_time)))
        return True


class Recent(Ascent):
    """Include a table pair whose final sample was followed by one more exposure."""
    def observed(self,now):
        return (super().observed(now) or
                upswing(self.marks,self.follow.samples,now,self.start_time,False,previous=True))
