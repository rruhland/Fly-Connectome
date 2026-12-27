"""CL1871. Reusable verified start states. Simulation evaluator only."""
from pathlib import Path
import numpy as np

from . import cycle_entry_score as replay, cycle_entry_run as run
from .cycle_entry import old, pair, sessions, films

study = replay.study
ROOT = Path("artifacts/cl1871_rebound_drive")
CACHE = ROOT/"bank.json.gz"


def states():
    files = [*study.inputs(),Path(__file__),ROOT/"PROTOCOL.md",Path(run.__file__),Path(replay.__file__),
             *(Path(m.__file__) for m in (old,old.films,old.audit,pair,pair.common,pair.fit))]
    law = study.weights()
    constants = old.archive.sim.constants()
    bank = []
    with pair.runtime() as (play,sim):
        for name,i in study.visits():
            if study.mode(name,i)!="active":
                continue
            slot = i%24
            path = study.donor(name,i)
            files.append(path)
            a, = pair.read(path)
            with study.config(name,i,law):
                p = old.mechanics(slot,a,constants)
                state = old.audit.initial(a)["table"]
                ref = replay.reconstruct(slot,a,"landing",p,state,law,None,replay.stop(a),play,sim)
            bank.append(dict(name=name,i=i,seed=a["seed"],params=p,state=state,
                             phases=ref["phases"],high=ref["high_phases"]))
            if i%4==3:
                print(name,i,pair.cpu(),flush=True)
    assert len(bank)==96
    sessions.base.write(CACHE,dict(bank=bank,cpu=pair.cpu(),pins=films.src.pins(files)))


if __name__=="__main__":
    with run.configured():
        states()
