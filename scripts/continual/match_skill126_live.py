"""Public CL2095 extension, with acquired movement support and no additional writes."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from . import match_skill126 as timed, match_skill126_lead as advance
from . import rally_action91_live as wide

LATERAL = .20
SHIFT = 3.


@dataclass(frozen=True)
class Skill:
    high: tuple
    timed: timed.Bank
    fence: float


def load(files):
    files.update({Path(__file__),Path(wide.__file__)})
    bank = timed.load(files)
    return Skill(advance.load(files),bank,wide.fence(bank.costs))


class Early(advance.Advance):
    """Only take over an earlier low preparation after lateral and height evidence."""
    def __init__(self, skill, limits):
        super().__init__(skill.high,limits,"rear")

    def begin(self, receipt, packet, ref, previous):
        value = super().begin(receipt,packet,ref,previous)
        if self.active is not None and abs(self.predicted[0]) < LATERAL:
            self.active = self.used = None
            return None
        return value


class Revision:
    def __init__(self, skill, original, limits, forecast, previous, last):
        self.skill = skill
        self.stroke = timed.Stroke(skill.timed,original,limits,forecast,previous,last)
        self.use = self.shift = None

    def step(self, packet, q, ref, old):
        if self.use is False:
            return old
        new = self.stroke.step(packet,q,ref,old)
        if self.use is None and self.stroke.info:
            info = self.stroke.info
            f = info["f"]
            self.shift = 60.*(self.stroke.f[2]-f[2])
            self.use = bool(abs(self.shift)>=SHIFT and .76<=f[1]<=1.18
                            and info["cost"]<=self.skill.fence)
        return new if self.use else old


def extend(base,skill):
    """Wrap an existing CL2095-compatible learner. The ordinary learner keeps its writes."""
    class Controller(base):
        def point(self):
            super().point()
            self.advance = self.revision126 = self.upper126 = None

        def forecast(self,t):
            sign = super().forecast(t)
            self.advance = None if self.current["high"] else Early(skill,self.limits)
            return sign

        def step(self,receipt,x,q,ref,view):
            ordinary = self.ordinary
            n,t = len(ordinary.requests),ordinary.phase
            last,previous = self.previous,getattr(self,"previous_q",None)
            u = super().step(receipt,x,q,ref,view)
            if ordinary.requests and ordinary.requests[-1].get("recovery")==t:
                self.advance = self.revision126 = self.upper126 = None
                return u
            if len(ordinary.requests)>n and self.advance is not None:
                forecast = ordinary.player.f
                if self.advance.used is not None:
                    self.upper126 = advance.Strike(self.advance,self.wide_skill,forecast,previous,last)
                elif not self.sign or self.branch=="rejoin":
                    self.revision126 = Revision(skill,self.wide_skill,self.limits,forecast,previous,last)
                self.advance = None
            if self.advance is not None:
                early = self.advance.begin(receipt,x,np.asarray(ref)[:5],last)
                if early is not None:
                    u = early
            if self.upper126 is not None:
                u = self.upper126.step(x,q,ref,u)
            elif self.revision126 is not None:
                u = self.revision126.step(x,q,ref,u)
            self.previous = np.array(u[:5])
            return u
    return Controller
