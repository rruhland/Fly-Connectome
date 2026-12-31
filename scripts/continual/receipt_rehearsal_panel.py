"""Compare direct feedback after independent rounds of synthetic practice."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import receipt_rehearsal_sim as practice
from .receipt_rehearsal_sim import motor,active,sim,test,ROOT,PLAN

ROLES = {"base":(0.,False), "prior":(1.,False), "half":(.5,True), "full":(1.,True)}


class Direct:
    """Opaque to the test apparatus. The player sees rate weights, not a court."""
    def __init__(self, actor, adjusted):
        self.estimate = actor.estimate
        self.value = adjusted.copy()

    def weights(self):
        return self.value.copy()


def run(index,roster=test.environment,output=ROOT):
    start = process_time()
    dest = output/f"panel-{index}.json.gz"
    if dest.exists():
        test.read(dest)
        return
    files = test.sources()|{Path(__file__),PLAN,Path(practice.__file__),Path(motor.__file__),
                            Path(practice.law.__file__),Path(practice.work.d.__file__)}
    original = test.ROOT/f"desk-{index}.json.gz"
    files.add(original)
    old = test.read(original)
    params = test.read(test.fit.FIT)["kernels"]
    table = np.array(sim.bank(files).weights)[:,:9]
    episodes = {}
    times = []
    stored = {}
    for name in test.fit.CHOICES:
        world = roster(index)
        host = params[name]
        for policy,(scale,learn) in ROLES.items():
            actor = active.prior.player("curve")
            response = motor.Response(table)
            rows = []
            basis = actor.weights()
            previous = None
            for j in range(len(world.p)):
                key = name,j,basis.tobytes(),actor.estimate().values().tobytes()
                if key not in stored:
                    stored[key] = test.play(world,j,host,Direct(actor,basis))
                row = dict(stored[key],before=actor.save(),update=previous)
                if policy=="base" or j==0:
                    fixed = old["histories"][name+"_carry"][j]
                    for k in ("q","command","power","strict","hits"):
                        assert row[k]==fixed[k]
                actor = active.prior.advance(actor,row)
                row["after"] = actor.save()
                rows.append(row)
                basis = actor.weights()
                if not scale or j+1==len(world.p):
                    continue
                clock = process_time()
                if learn:
                    practice.observe(response,row)
                elif np.any(row["command"]):
                    response.valid+=1
                # Only the attempt number determines the practice random draw.
                # The evaluation room, response law and camera are unavailable.
                w,best,previous = practice.rehearse(actor,response,202351+j)
                np.testing.assert_array_equal(w,basis)
                basis = best if scale==1. else w+scale*(best-w)
                times.append(process_time()-clock)
            episodes[name+"_"+policy] = rows
        episodes[name+"_frozen"] = old["histories"][name+"_frozen"]
    record=dict(i=index,histories=episodes,trials=len(stored),times=times,pins=test.pins(files),
                group=old["group"],cpu=process_time()-start)
    test.store(dest,record)
    print(index,old["group"],{k:sum(z["power"] for z in v) for k,v in episodes.items()},
          round(record["cpu"],2),flush=True)


if __name__=="__main__":
    for i in range(int(sys.argv[1]) if len(sys.argv)>1 else 8):
        run(i)
