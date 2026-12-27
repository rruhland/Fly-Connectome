"""CL1916. Independent simulation reissue and eligibility for every cached action."""
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np
from . import phase_motor_fit as training
from . import motion_return_score as prior, recognize_motion as test, rebound_curve as model
from .recognize_motion import LAWS,ROLES,pair,sessions,films,distill,ROOT,RESULT
from .motion_return_score import source

READOUT = prior.readout


def readout(e,k):
    x = READOUT(e,"rehearsal")
    if k=="rehearsal" or not e["frames"]:
        return x
    onset = next((j for j,t in enumerate(e["frames"]) if t["effect"]["n"]>=1),len(e["x"]))
    h = e["frames"][0]["choice"]["originalH"]
    phase = [t["sharedPhase"] for t in e["frames"] if "sharedPhase" in t]
    np.testing.assert_allclose(phase,np.arange(onset,len(e["x"]))-h,atol=1.e-9,rtol=0)
    return distill.apply(x[0],h,onset,np.array([test.weights()]))


def verify(i,k,law,files,constants,screen):
    f = test.path(i,k,law).with_name(f"impulse-{i}.json.gz")
    end = time.monotonic()+180
    while not f.exists():
        if time.monotonic()>end:
            raise FileNotFoundError(f)
        time.sleep(.5)
    files.append(f)
    records = pair.read(f)["impulses"]
    with test.config(i,k,law):
        r,proof,_,state = source.old.verify(i,test.fresh.mode(i),files)
        assert not proof["removed"] and r["seed"]==test.FIRST+i
        assert len(records)==len(r["contacts"])
        if i>=24:
            assert r["level"] is None and not any(t["started"] for t in r["trace"])
            return r,proof,None
        p = source.old.mechanics(i,r,constants)
        e = source.bench.prepare(i,r,p,state,test.study.law("online"),screen)
        e["setup"] = pair.fit.law.calibration(law,.62,2.,0.)
        for hit in records:
            value = test.prior.physics.material.apparent(e["setup"],hit["closing"],hit["radius"])
            assert abs(value-hit["coefficient"])<1.e-10
    return r,proof,e


def main():
    files = [*test.inputs(),Path(__file__),*(Path(m.__file__) for m in
             (training,model,prior,source,prior.actor,prior.grade,prior.motion_alternative,source.old,
              source.bench,model.arc_balance,model.arc_balance.arc,pair.common))]
    constants = source.old.archive.sim.constants()
    screen = source.bench.governor.screen.weights()
    rows,proofs = [],[]
    with pair.runtime() as (play,sim),patch.object(prior,"readout",readout):
        for i in range(26):
            for law in LAWS if i<24 else LAWS[:1]:
                batch = [verify(i,k,law,files,constants,screen) for k in ROLES]
                refs = prior.before(batch[0][0],batch[1][0])
                proofs.extend([t[1] for t in batch])
                if i>=24:
                    assert refs["first_command"] is None
                    continue
                stop = min(e["stop"] for _,_,e in batch)
                start = batch[0][2]["r"]["start"]
                row = dict(panel=law,i=i,seed=test.FIRST+i,start=start,stop=stop,**refs)
                for j,k in enumerate(ROLES):
                    r,_,e = batch[j]
                    assert e["r"]["start"]==start
                    s = prior.replay(k,r,e,stop,play,sim)
                    hit = next((t for t in e["frames"] if t["effect"]["n"]>=1),None)
                    if refs["first_command"] is not None:
                        assert hit is not None and refs["first_command"]>=start+e["frames"].index(hit)
                    row[k] = dict(s,lesson=model.lesson(model.contacts(r["detections"])))
                rows.append(row)
                print(i,law,[int(row[k]["n"]) for k in ROLES],pair.cpu(),flush=True)
    sessions.base.write(RESULT,dict(rows=rows,proofs=proofs,pins=films.src.pins(files),
                        generation=sum(s["cpu"] for s in proofs),cpu=pair.cpu()))


if __name__=="__main__":
    main()
