"""Sensory phase feedback on public optical marks and joint counts.

There are no release labels, simulation, hardware or playback imports here.
"""
from dataclasses import dataclass
from math import cos, exp, floor, isfinite, remainder, sin, sqrt, tanh, tau

PRIOR=.260
TERMS=18
WIDTH=4+3*TERMS


def clip(x,lo=-1.6,hi=1.6):
    return min(max(x,lo),hi)


def brake(room):
    return min(8,room,floor((room+4)*.5))


@dataclass
class Memory:
    period: float = PRIOR
    count: int = 0

    def observe(self,interval):
        if .17<=interval<=.42:
            self.period+=(.23 if self.count else .55)*(clip(interval,.195,.35)-self.period)
            self.count+=1

    def save(self):
        return [self.period,self.count]


class Phase:
    """One attempt, with optional memory from earlier attempts in this installation."""
    def __init__(self,weights,memory,mode):
        self.w=tuple(map(float,weights))
        if len(self.w)!=WIDTH or not all(map(isfinite,self.w)):
            raise ValueError("Expected finite phase coefficients")
        if mode not in ("carry","frozen","reverse","reset"):
            raise ValueError(mode)
        self.mode=mode
        self.memory=memory if mode!="reset" else Memory()
        self.last=self.min_time=-1.
        self.old_v=self.phase=self.seen=self.drift=self.strength=0.

    def read(self,ref,rate,q,dq,now,h,v,offset,horizontal,stamp,dt,fresh):
        if not all(map(isfinite,(now,h,v,offset,horizontal,stamp,dt))) or stamp>now or dt<=0:
            raise ValueError("Invalid observation")
        if self.last>=0 and self.last>=now:
            raise ValueError("Nonmonotone control read")
        ref,rate,q,dq=(tuple(map(float,row)) for row in (ref,rate,q,dq))
        if any(len(x)!=3 or not all(map(isfinite,x)) for x in (ref,rate,q,dq)):
            raise ValueError("Invalid joint measurement")
        w=self.w
        first=self.last<0
        minimum=fresh and not first and self.old_v<=0 and v>0 and h<.098
        low=stamp-.5*dt
        if minimum:
            low-=dt*v/(v-self.old_v)
            if self.min_time>=0 and self.mode!="frozen":
                self.memory.observe(low-self.min_time)
            self.min_time=low
        m=(self.memory.period-PRIOR)*(-1 if self.mode=="reverse" else 1)
        period=clip(PRIOR+.04*tanh(w[0])+m*(.8+.6*tanh(w[1])),.184,.362)
        omega=tau/period
        if not first:
            self.phase+=omega*(now-self.last)
        if fresh or first:
            self.old_v=v
            self.drift+=.40*(clip(horizontal,-.4,.4)-self.drift)
            z=max(0.,h-.020)
            speed=clip(v-.5*9.81*dt,-2.4,2.4)
            magnitude=sqrt(speed*speed+19.62*z)
            lag=now-stamp+.040
            age=(magnitude-speed)/9.81
            left=(magnitude+speed)/9.81
            # Blend to the nearer visible end of the arc, wrapping at one turn.
            observed=omega*(now-low+.040 if minimum else lag+(age if speed>0. else -left))
            gain=.49+.32*tanh(w[2])
            if first:
                self.phase=observed
            else:
                self.phase+=gain*remainder(observed-self.phase,tau)
            self.seen=now
            self.strength=clip((magnitude-1.16)/.63)
        self.last=now
        u=sum(ref)/3.
        e=u-sum(q)/3.
        r=sum(rate)/3.
        a=sum(dq)/3.
        s,c=sin(self.phase),cos(self.phase)
        persistence=exp(-max(0.,now-self.seen-.035)*14.)
        b=clip(m/.05)
        dx=clip(self.drift/.18)
        corr=clip(offset/.05)+tanh(w[3])*dx
        output=[]
        for k in range(3):
            x=(1.,s,c,clip(v/1.4),clip((h-.073)/.08),self.strength,
               b,b*s,b*c,clip(u/22.),clip((ref[k]-u)/18.),clip(e/13.),
               clip(r/6.),clip((rate[k]-r)/5.),clip(a/4.),clip(dq[k]/5.),clip(corr),dx)
            value=0.
            for j,y in enumerate(x):
                value+=w[4+k*TERMS+j]*y
            lo=max(-brake(34.+ref[k]),rate[k]-4.)
            hi=min(brake(34.-ref[k]),rate[k]+4.)
            if lo>hi:
                raise ValueError("Inconsistent previous references")
            output.append(clip(round(5.*value*persistence),lo,hi))
        return output
