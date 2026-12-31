"""CL2019. Playback of public direct controls on each distinct response law."""
from contextlib import contextmanager
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

import numpy as np

from . import receipt_court_fit as fit, edge_return_live as active, edge_return_panels as worlds
from .receipt_court_fit import sim,read,store,ROOT,pins

GROUPS = ("weak","lively","nonlinear","dissipative")
METHODS = ("carry","frozen","change")


def environment(index):
    seed = 201900+index
    group = GROUPS[index%4]
    rng = np.random.default_rng(seed)
    p = worlds.earlier.make(rng,group,4)
    p[:,106] = 0.
    return worlds.world(p,seed,bool((index//4)%2),group,"receipt")


class Apparatus:
    """Change only the backend of the experimental simulator."""
    def __init__(self, law):
        self.law = np.asarray(law)
        self.latest = None

    def __getattr__(self,name):
        return getattr(sim.replay.court,name)

    def Court(self,params):
        self.latest = sim.Court(params,self.law)
        return self.latest


def play(world, j, law, actor):
    # Simulated acknowledgement is for evidence timing only in this pre-existing
    # comparison. The learned kernel uses actual nominal elapsed motion at the
    # 30 Hz sample times and the endpoint interpolation between them.
    state = actor.estimate().values()
    weights = actor.weights()
    params,cues = active.coefficients("side")
    assert cues=="side"
    slot = Apparatus(law)
    with patch.object(active.s,"c",slot):
        row = active.trial(weights,params,state,cues,None,0.,world.p[j],world.seeds[j],
                           world.scenes[j],world.shifted[j],"paired")
    row.update(reading=row.pop("supported"),weights=weights.tolist(),state=state.tolist())
    u = np.array(row["command"],float)
    # Reconstruct the complete movement independently from the issued targets.
    a = sim.Court(world.p[j],law)
    q = a.advance(u[None],dense=True)
    assert active.s.c.contacts(q).tolist()==row["hits"]
    after = a.advance(np.tile(u[-1],(1,15,1)))
    pitch = slice(2,5)
    arm = np.vstack([np.zeros((1,3)),q[0,:,-1,pitch],after[0,:,pitch]])
    row["q"] = arm.tolist()
    np.testing.assert_allclose(arm[-1],slot.latest.body.ring[0,:,0],rtol=0.,atol=1.e-9)
    return row


def sources():
    modules = (active,active.pilot,active.pilot.train,active.pilot.train.work,active.records,
        active.active,active.active.motor,active.active.motor.rates,active.active.law,active.guard,
        active.prior,active.prior.learn,active.prior.learn.observation,active.prior.p,active.replay,
        active.replay.release_optics, active.s,active.s.cam,active.s.session,active.s.stream,
        active.s.audit,worlds,worlds.earlier,worlds.earlier.c,worlds.earlier.c.earlier,fit)
    return {Path(__file__),*[Path(m.__file__) for m in modules],fit.PLAN,fit.FIT,
            active.pilot.train.archive("all"),active.prior.p.ROOT/"curve-198103.npz"}


def run(index):
    start = process_time()
    dest = ROOT/f"desk-{index}.json.gz"
    if dest.exists():
        read(dest)
        return
    params = read(fit.FIT)["kernels"]
    world = environment(index)
    stored = {}
    rows = {}
    for key in fit.CHOICES:
        for mode in METHODS:
            if mode=="change" and key=="same":
                continue
            actor = active.prior.player("curve")
            history = []
            for j in range(len(world.p)):
                current = "same" if j<2 and mode=="change" else key
                token = j,current,actor.weights().tobytes(),actor.estimate().values().tobytes()
                if token not in stored:
                    stored[token] = play(world,j,params[current],actor)
                row = dict(stored[token],model=current,before=actor.save())
                if mode!="frozen":
                    actor = active.prior.advance(actor,row)
                history.append(dict(row,after=actor.save()))
            rows[key+"_"+mode] = history
    for key in fit.CHOICES:
        carry = rows[key+"_carry"]
        assert carry[0]["command"]==rows[key+"_frozen"][0]["command"]
        if key!="same":
            changed = rows[key+"_change"]
            assert changed[:2]==rows["same_carry"][:2]
            assert changed[2]["before"]==rows["same_carry"][2]["before"]
    result = {name:[r["power"] for r in v] for name,v in rows.items()}
    store(dest,dict(pins=pins(sources()),i=index,params=world.p.tolist(),group=world.group,
                    trials=len(stored),histories=rows,cpu=process_time()-start))
    print(index,world.group,len(stored),result,round(process_time()-start,2),flush=True)


if __name__=="__main__":
    for i in range(int(sys.argv[1]) if len(sys.argv)>1 else 8):
        run(i)
