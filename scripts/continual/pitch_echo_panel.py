"""CL2026. Reissue with the original camera delays, optical gates and receipts."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import pitch_echo_probe as probe, receipt_court_panel as delivery
from .pitch_echo_probe import policy,live,work,ROOT

PATH=ROOT/"paired.json.gz"
PLAN=ROOT/"PAIRED.md"
ROLES=("stock","memory","erase","static","frozen")


class Echo(live.Perturbed):
    def attach(self,p,r):
        self.changes=policy.Readout(p,1,r)
        self.max_bias=0.

    def infer(self,ref,rate,q,dq,cue):
        before=self.weights
        self.weights=self.changes.apply(before,ref[None],rate[None],q[None],dq[None],
                      np.array([cue.height]),np.array([cue.speed]),np.array([True]))[0]
        self.max_bias=max(self.max_bias,float(abs(self.weights-before).max()))
        try:
            return super().infer(ref,rate,q,dq,cue)
        finally:
            self.weights=before


def room(i):
    seed=202660+i
    group=live.records.bank.cal.GROUPS[i%8]
    p=live.records.bank.cal.draw(np.random.default_rng(seed),i%8,4)
    return delivery.worlds.world(p,seed,i>=8,group,"echo")


def play(patch_params,actor,world,j):
    instances=[]
    def make(*args,**kwargs):
        session=Echo(*args,**kwargs)
        session.attach(*patch_params)
        instances.append(session)
        return session
    w=actor.weights()
    state=actor.estimate().values()
    params,cues=live.coefficients("side")
    with patch.object(live,"Perturbed",make):
        r=live.trial(w,params,state,cues,None,0.,world.p[j],world.seeds[j],world.scenes[j],
                     world.shifted[j],"paired")
    r.update(reading=r.pop("supported"),max_bias=instances[0].max_bias)
    return r


def run():
    start=process_time()
    files=delivery.sources()-{delivery.fit.PLAN,delivery.fit.FIT}
    files.update({Path(__file__),PLAN,probe.OUT,ROOT/"memory.npz",ROOT/"static.npz",
                  Path(policy.__file__),Path(probe.__file__),Path(probe.fit.__file__)})
    params=probe.models()
    params["frozen"]=params["memory"]
    groups=[]
    for i in range(16):
        world=room(i)
        memory={k:live.prior.player("curve") for k in ROLES}
        history={k:[] for k in ROLES}
        for j in range(4):
            for k,a in list(memory.items()):
                v=play(params[k],a,world,j)
                v["before"]=a.save()
                if k!="frozen":
                    memory[k]=live.prior.advance(a,v)
                v["after"]=memory[k].save()
                history[k].append(v)
                if k=="stock":
                    assert v["max_bias"]==0.
                    u=live.trial(a.prior if not j else init,*live.coefficients("side")[:1],
                        level if j else live.prior.player("curve").estimate().values(),"side",None,0.,
                        world.p[j],world.seeds[j],world.scenes[j],world.shifted[j],"paired")
                    for key in ("power","command","hits"):
                        assert u[key]==v[key]
                    init=memory[k].weights()
                    level=memory[k].estimate().values()
        assert history["memory"][0]["command"]==history["frozen"][0]["command"]
        groups.append(dict(i=i,label=world.group,history=history))
        print(i,[sum(r["power"] for r in history[k]) for k in ROLES],round(process_time()-start,2),
              flush=True)
    delivery.store(PATH,dict(groups=groups,cpu=process_time()-start,pins=delivery.pins(files)))


if __name__=="__main__":
    run()
