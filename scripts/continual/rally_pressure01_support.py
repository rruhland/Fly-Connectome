"""CL2101. Require a feasible learned motion and a public warning."""
from pathlib import Path
import sys
import numpy as np
from . import rally_pressure01_develop as study
from .rally_pressure01_develop import ROOT,stage,actor,live,fit,motor

PLAN=ROOT/"SUPPORT.md"
PILOT=ROOT/"support.json.gz"
ROLES=dict(carry="strong",carry_fixed="strong",consistent="consistent",pooled="pooled")


def margin(body,goal):
    q=goal[:5]
    pose=live.eye.basis(body,np.array([q-3.*goal[5:10],q]))
    return pose[:,2]-.76-.076*np.sqrt(np.maximum(0.,1.-pose[:,5]**2))


def credible(result):
    return (result["d"]<1. and result["cost"]<15. and 9.<result["t"]<27. and
            min(result["margin"])>.020)


def aligned(old,current):
    return (old is not None and np.linalg.norm(current)>.060 and
            current@old>.055*np.linalg.norm(current))


def read_prior(body,bank,s):
    # The original CL2017 demonstrations are the prefix of each memory.
    fixed=live.eye.Map()
    fixed.keys=bank.keys[:402]
    fixed.values=bank.values[:402]
    return live.pulse(body,fixed,s)[0]


class Stroke(actor.Stroke):
    def signal(self,s):
        risk,f=live.pulse(self.body,self.maps[s["k"]],s)
        strong=np.linalg.norm(risk)>.075
        repeated=aligned(getattr(self,"previous_risk",None),risk)
        self.previous_risk=risk
        if s["k"]==4:
            return None
        ready=strong
        if self.mode=="consistent":
            ready=strong or repeated
        if self.mode=="pooled":
            fixed=read_prior(self.body,self.maps[s["k"]],s)
            ready=strong or (np.linalg.norm(fixed)>.075 and aligned(risk,fixed))
        if ready and fit.trigger(s,2.*risk,f):
            return risk,f
        return None

    def decision(self,s,risk,f):
        result=super().decision(s,risk,f)
        result["margin"]=margin(self.body,result["goal"])
        return result if credible(result) else None

    def step(self,x,q,ref,original):
        k=self.t
        self.t+=1
        if self.info is None:
            self.q.append(np.array(q[:5]))
            self.ref.append(np.array(ref[:5]))
            self.x.append(x)
            if k in self.maps:
                s=live.eye.read(self.body,self.forecast,self.x,self.q,self.ref,k)
                signal=self.signal(s)
                if signal is not None:
                    self.info=self.decision(s,*signal)
                    if self.info is not None:
                        self.tail=motor.rates(self.info["goal"],self.info["f"],k,
                            self.ref[k],self.previous,self.limits,self.lag)
        if self.info is None:
            self.previous=np.array(original[:5])
            return self.previous
        return self.tail[k-self.info["at"]]


if __name__=="__main__":
    sys.setrecursionlimit(8500)
    study.evaluate(stage.DEV,ROLES,PILOT,build=Stroke,activated=True,extra={PLAN,Path(__file__),study.PILOT})
