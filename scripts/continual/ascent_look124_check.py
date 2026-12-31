"""CL2124. Contact and behavior on a fixed public prefix plus matched sensitivity checks."""
from dataclasses import asdict,replace
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import ascent_look124_pilot as pilot, ascent_look124_live as live
from .ascent_look124_pilot import ROOT,checked,save,fit,match,sample,old,motor

PLAN = ROOT/"SELECTION.md"
FILES = {"practice":ROOT/"practice.json.gz","transfer":ROOT/"transfer.json.gz"}
LOCK = ROOT/"LOCK.md"
VALID = ROOT/"arrivals.json.gz"


def lock(files):
    pins = {s[66:]:s[:64] for s in LOCK.read_text().splitlines() if s[64:66]=="  "}
    assert len(pins)>=4 and fit.pins(pins)==pins
    files.add(LOCK)


def select(data):
    vectors = np.array(data["vectors"])
    y = np.array([r["legal"] for r in data["samples"]],bool)
    losses = (y[:,0:1]&~y).sum(0)
    i = int(np.lexsort((np.arange(len(vectors)),np.linalg.norm(vectors,axis=1),-y.sum(0),losses))[0])
    assert not losses[i] and y[:,i].sum()>y[:,0].sum()
    return i,vectors[i]


def delayed(tape,alert,track,rates):
    """Wait until the old CL2110 optical threshold before the first movement change."""
    for k,p in enumerate(track):
        if k<alert.at or p is None or p[1]>-1.16 or p[5]<=0. or p[4]>=-.85:
            continue
        new = replace(alert,at=k)
        return motor.pulse(tape,new,rates),k if new.active else None
    return tape,None


def respond(row,rates,models):
    held = np.asarray(row["tape"])
    refs = motor.arc.TRACK.references(np.asarray(row["ref"]),held,np.array(row["limits"]))
    body,shift,weights = models
    drive = pilot.SimpleNamespace(body=body,shift=shift,tape=held,
                        measured=motor.arc.TRACK.prediction(refs,weights))
    eye = live.Reading(rates)
    for k,packet in enumerate(row["packet"]):
        eye.observe(drive,k,packet)
        if eye.reader.at==k:
            break
    return eye,drive.tape


def inspect(court,row,rates,models):
    baseline = np.asarray(row["tape"])
    reader,tape = respond(row,rates,models)
    alert = reader.reader.alert
    arms = {"held":match.env.fixed(baseline)}
    delay = None
    if reader.change is not None:
        deferred,delay = delayed(baseline,alert,row["packet"],rates)
        arms.update(drive=match.env.fixed(tape),late=match.env.fixed(deferred),
                   reverse=match.env.fixed(motor.pulse(baseline,alert,-rates)))
    state = fit.state(row)
    proof = court.run(state,arms,heights=(0.,))
    assert proof["held"]["grades"][0]==row["base"]
    if reader.change is not None:
        n = min(int(np.ceil(proof[k]["grades"][0]["approach"][0]*60.)) for k in ("held","drive"))
        assert reader.change<n
        old.shadow.measure(court,state,{k:proof[k] for k in ("held","drive")},n)
    tapes = np.asarray([u["tape"] for u in proof.values()])
    checks = np.stack([old.perturb(court,state,tapes,name) for name in old.SHIFTS],axis=1)
    for r,x in zip(proof.values(),checks,strict=True):
        assert x[0].tolist()==[r["grades"][0][k] for k in ("hit","win")]
        r["checks"] = x.tolist()
    return dict(index=row["index"],flight=row["flight"],change=reader.change,delay=delay,
                at=reader.reader.at,signal=asdict(alert) if alert else None,results=proof)


def run(stage):
    files = {PLAN,Path(__file__),Path(pilot.__file__),Path(old.shadow.__file__)}
    if stage=="practice":
        data = checked(pilot.OUT,files)
        i,rates = select(data)
        if not live.MODEL.exists():
            save(live.MODEL,{pilot.OUT,PLAN,Path(__file__)},rates=rates.tolist(),selected=i)
        np.testing.assert_array_equal(live.load(files),rates)
        source = pilot.practice(files)
    elif stage=="transfer":
        lock(files)
        source = checked(VALID,files)["rows"]
    else:
        raise ValueError(stage)
    rates = live.load(files)
    checked(live.MODEL,files)
    models = sample.high.load(files)
    rows = []
    with match.native(files) as court:
        files.add(Path(court.job.fork.engine.native.advance.__file__))
        for row in source:
            u = inspect(court,row,rates,models)
            rows.append(u)
            if u["change"] is not None:
                print(row["index"]," ".join("".join("+" if w else "-" for _,w in a["checks"])
                          for a in u["results"].values()),round(process_time(),1),flush=True)
    save(FILES[stage],files,rows=rows,shifts=list(old.SHIFTS))


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run(sys.argv[1])
