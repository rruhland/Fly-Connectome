"""CL2094. Correct the signed finite difference without changing any other fit."""
from functools import partial
from pathlib import Path
import sys

import numpy as np

from . import rally_contact94_transfer as prior
from .rally_contact94_transfer import ROOT,trial,checked,study,score

PLAN = ROOT/"SIGN.md"
MOTOR = ROOT/"signed.npz"
FIT = ROOT/"signed.json"
PILOT = ROOT/"corrected.json.gz"
RESULT = ROOT/"corrected.json"
LOCK = ROOT/"signed-lock.json"
TEST = ROOT/"repeat.json.gz"
REPORT = ROOT/"repeat.json"


def corrected(impulse):
    target = study.teacher.WIDTH
    weight = np.array([.066]*5+[.053]*5)
    forward = impulse.T*weight/target[:,None]
    learner = np.linalg.solve(forward.T@forward+.75*np.eye(10),-forward.T)
    response = learner*weight[:,None]/target
    return response, np.diag(impulse.T@response)


def fit():
    files = {PLAN, Path(__file__)}
    checked(prior.LOCK,files)
    old = checked(study.teacher.FIT,files)
    pulse = checked(study.teacher.pulse.PULSES,files)
    probes = np.asarray(pulse["probes"])
    np.testing.assert_array_equal(probes[:10],pulse["size"]*np.eye(10))
    np.testing.assert_array_equal(probes[10:],-probes[:10])
    lookup = {tuple(r["index"]):r for r in old["rows"]}
    body = trial.archive.ingredients(files)
    data = study.actor.load(files)
    new = data.values.copy()
    authority = []
    for meta,p,*_ in trial.streams("earlier",files):
        row = lookup.get(tuple(meta["index"]))
        if row is None:
            continue
        # The previous acquisition stored (negative - positive) / (2*size).
        positive_minus_negative = -np.asarray(row["impulse"])
        inverse,change = corrected(positive_minus_negative)
        assert np.all(change<=1.e-12)
        np.testing.assert_allclose(inverse,-np.asarray(row["matrix"]),atol=1.e-12,rtol=0.)
        state = trial.model.views(body,**p)["closure"]
        key,sign = trial.model.key(body,state)
        j = len(authority)
        np.testing.assert_array_equal(key,data.keys[j])
        axis = np.tile([sign,1.,1.,1.,sign],2)
        new[j,3:] = (axis[:,None]*inverse*[sign,1.,sign,1.,1.]).ravel()
        authority.append(change)
    assert len(authority)==len(data.keys)
    np.testing.assert_allclose(new[:,3:],-data.values[:,3:],atol=1.e-12,rtol=0.)
    with MOTOR.open("xb") as out:
        np.savez_compressed(out,keys=data.keys,values=new)
    trial.save(FIT,files|{MOTOR},n=len(authority),response=authority)
    print(len(authority),np.mean(authority,0),flush=True)


def build(files):
    checked(FIT,files)
    files.update([MOTOR,Path(study.actor.__file__)])
    memory = trial.model.Map()
    with np.load(MOTOR) as data:
        memory.keys,memory.values = data["keys"],data["values"]
    return partial(study.actor.Stroke,effects=memory)


def pilot():
    files=set()
    factory=build(files)
    trial.run(("next",),("earlier",),study.ROLES,PILOT,factory,extra=files)


def seal():
    files={Path(__file__)}
    cohort=checked(RESULT,files)["groups"]["all"]["all"]
    def order(name):
        x=cohort[name]
        return (len(x["overlap"]),-x["shift"]["net"],len(x["shift"]["displaced"]),
                -x["stable"],x["motion"]["measured"]["jerk"])
    best=min(("protect","pace"),key=order)
    scale=study.ROLES[best]
    trial.save(LOCK,files,selected=best,roles=dict(carry=scale,carry_fixed=scale))
    print(best,flush=True)


def test():
    files=set()
    receipt=checked(LOCK,files)
    factory=build(files)
    trial.run(trial.TRANSFER,trial.DEV,receipt["roles"],TEST,factory,extra=files)


if __name__=="__main__":
    sys.setrecursionlimit(8600)
    {"fit":fit,"pilot":pilot,"seal":seal,"test":test,"development":lambda:score.report(PILOT,RESULT),
     "score":lambda:score.report(TEST,REPORT)}[sys.argv[1]]()
