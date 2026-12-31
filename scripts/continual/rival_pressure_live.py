"""CL2000. Pressure on a settled wide stroke. Only public values in this module."""
import numpy as np

from . import rally_handover_live as base, rival_pressure as model


def candidate(kind,pending):
    return kind=="wide" and pending is None


def origin(reader,f,ref,normal,original,bridge):
    """Recover the earlier joint code, including the existing tilt if activated."""
    z=reader.read(f,ref,*base.prior.OPTION)
    if original in ("wide","low") or not bridge:
        return z
    sign=np.sign(z[0])
    lift=(normal[0]*np.sin(z[4])+normal[1]*np.cos(z[4]))*np.cos(z[1:4].sum())
    amount=np.clip((lift-.415)*1.23,0.,.165)
    z[0]+=sign*.64*amount
    z[4]+=sign*amount
    z[5]-=sign*.055*amount
    z[10]+=.8*amount
    return z


class Controller(base.Controller):
    def __init__(self,ordinary,models):
        library,self.practice,self.mode=models
        super().__init__(ordinary,library)
        if self.mode not in model.STRENGTH:
            raise ValueError("invalid pressure mode")

    def cue(self,t,ref,f):
        super().cue(t,ref,f)
        a=self.move
        if not candidate(self.branch,a.trigger):
            return
        weight=self.practice.weight(f)
        self.current["pressure"]=weight
        if not weight and self.mode!="unconditional":
            return
        z=origin(self.models.wide,f,a.ref,self.models.normal,a.original,a.bridge)
        previous=self.practice.commands(f,z,a.ref,self.limits,"stock")
        if not np.array_equal(a.drive,previous):
            raise ValueError("earlier drive changed")
        a.drive=self.practice.commands(f,z,a.ref,self.limits,self.mode)
