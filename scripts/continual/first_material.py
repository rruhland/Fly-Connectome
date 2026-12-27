"""CL1931. Render the already trained CL1926 preparation in CL1909."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import impact_coverage_fit as fit, motion_return as exp, motion_return_score as audit
from .impact_coverage_fit import pair,films,train,sessions

ROOT = Path("artifacts/cl1931_first_material")
JS = Path(__file__).with_suffix(".cjs")
RESULT = ROOT/"results.json.gz"
NAME = "rehearsal"


def inputs():
    return [*exp.inputs(),exp.JS,ROOT/"PROTOCOL.md",Path(__file__),JS,fit.MODEL,
            *(Path(m.__file__) for m in (fit,fit.actor,exp,audit,train))]


def weights():
    return pair.read(fit.MODEL)["models"]["broad"]["w"]


@contextmanager
def config(i):
    policy = dict(exp.policy(NAME),earlier=weights())
    with (patch.multiple(exp,ROOT=ROOT,JS=JS,policy=lambda _:policy), exp.config(i,NAME)):
        yield


def generate(start,end):
    pins = films.src.pins(inputs())
    for i in range(start,end):
        with config(i):
            file = exp.path(i,NAME)
            file.parent.mkdir(parents=True,exist_ok=True)
            if file.with_name("cost-"+file.name.removesuffix(".gz")).exists():
                continue
            exp.trial.generate(i,exp.fresh.mode(i),pins)


def verify(i,files,constants,screen,play,sim):
    original = exp.path(i,NAME)
    files.append(original)
    old, = pair.read(original)
    with config(i):
        r,proof,_,state = audit.source.old.verify(i,exp.fresh.mode(i),files)
        assert not proof["removed"] and r["seed"]==exp.FIRST+i
        before = audit.before(old,r)
        if i>=24:
            assert before["first_command"] is None and not any(t["started"] for t in r["trace"])
            return None,proof
        p = audit.source.old.mechanics(i,r,constants)
        e = audit.source.bench.prepare(i,r,p,state,exp.study.law("online"),screen)
    read = audit.readout
    def earlier(e,k):
        b = read(e,k)
        if not e["frames"]:
            return b
        return fit.actor.apply(b[0],e["frames"][0]["choice"]["originalH"],np.array([weights()]))
    with patch.object(audit,"readout",earlier):
        slot = audit.replay(NAME,r,e,e["stop"],play,sim)
    return dict(i=i,seed=r["seed"],broad=slot,**before),proof


def main(start,end):
    files = [*inputs(),Path(audit.source.old.__file__),Path(audit.source.bench.__file__),
             Path(audit.grade.__file__),Path(audit.motion_alternative.__file__)]
    constants = audit.source.old.archive.sim.constants()
    screen = audit.source.bench.governor.screen.weights()
    rows,proofs = [],[]
    with pair.runtime() as (play,sim):
        for i in range(start,end):
            row,proof = verify(i,files,constants,screen,play,sim)
            proofs.append(proof)
            if row:
                rows.append(row)
                print(i,int(row["broad"]["n"]),pair.cpu(),flush=True)
    if start==0 and end==26:
        sessions.base.write(RESULT,dict(rows=rows,proofs=proofs,pins=films.src.pins(files),
                            generation=sum(s["cpu"] for s in proofs),cpu=pair.cpu()))


if __name__=="__main__":
    (generate if sys.argv[1]=="generate" else main)(int(sys.argv[2]),int(sys.argv[3]))
