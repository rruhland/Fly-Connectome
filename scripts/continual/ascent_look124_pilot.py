"""CL2124. Measure remaining control authority over the original shared preparation."""
from dataclasses import asdict
from pathlib import Path
import sys
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from . import ascent_look124 as motor, high_drive113_cases as source
from .high_drive113_cases import checked,save,fit,match,sample,old
from .ascent_look124 import ROOT

OUT = ROOT/"pilot.json.gz"


def practice(files):
    return [r for path in (source.TRAIN,source.VALID) for r in checked(path,files)["rows"]]


def public(row,models):
    body,shift,weights = models
    tape = np.array(row["tape"])
    refs = motor.arc.TRACK.references(np.array(row["ref"]),tape,np.array(row["limits"]))
    drive = SimpleNamespace(body=body,shift=shift,measured=motor.arc.TRACK.prediction(refs,weights),tape=tape)
    reader = motor.Read()
    for k,packet in enumerate(row["packet"]):
        reader.observe(drive,k,packet)
        if k==reader.at:
            break
    return reader.alert


def vectors():
    rng = np.random.default_rng(212400)
    steps = np.array([.16,.22,.25,.20,.13,.15,.24,.20,.24,.13])
    v = np.concatenate([np.eye(10)*steps,np.eye(10)*steps*2.,rng.normal(size=(16,10))*steps*.75])
    return np.vstack((np.zeros(10),v,-v))


def grade(court,s,batch):
    a = court.native
    cut = court.body.restore(s,a,court.hand,court.long)
    engine = court.job.fork.engine.native.advance
    with patch.object(engine,"LEAD",14):
        result,_ = engine.extended(a,court.env[1],cut,bool(s["latch"]),batch)
    return result


def probe(court,r,alert,v):
    b = motor.pulse(np.asarray(r["tape"]),alert,v)
    g = grade(court,fit.state(r),b)
    a = g["approach"]
    np.testing.assert_array_equal(a[0],r["base"]["approach"])
    gap = a[:,1:4]-a[:,4:7]
    n = a[:,7:10]
    radial = gap-np.sum(gap*n,axis=1,keepdims=True)*n
    return dict(legal=g["legal"].astype(bool).tolist(),hit=(a[:,18]>0).tolist(),face=radial.tolist(),
           approach=a.tolist(),landing=g["landing"].tolist(),departure=g["exit"].tolist())


def run():
    files = {Path(__file__),Path(motor.__file__),Path(source.__file__),ROOT/"PROTOCOL.md"}
    rows = practice(files)
    models = sample.high.load(files)
    v = vectors()
    samples = []
    with match.native(files) as court:
        files.add(Path(court.job.fork.engine.native.advance.__file__))
        for r in rows:
            alert = public(r,models)
            if alert is None or not alert.active:
                continue
            measured = probe(court,r,alert,v)
            samples.append(dict(index=r["index"],alert=asdict(alert),**measured))
            print(r["index"],int(r["base"]["win"]),sum(measured["legal"]),
                  np.round(np.quantile(np.array(measured["face"])[:,2]*1000,[0,.5,1]),1),
                  round(process_time(),1),flush=True)
    save(OUT,files,samples=samples,vectors=v.tolist())


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run()
