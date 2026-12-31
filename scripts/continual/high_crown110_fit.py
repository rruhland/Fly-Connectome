"""CL2110. Shared rate acquisition from archived matched high forehands only."""
from dataclasses import asdict
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch
import gzip
import json
import sys

import numpy as np

from . import high_crown110 as motor, high_crown110_cases as sample
from .high_crown110_cases import ROOT, match, old, pins

TRAIN = ROOT/"training.json.gz"
FIT = ROOT/"practice.json.gz"


def save(path, files, **values):
    raw = json.dumps(dict(**values, pins=pins(files), cpu=process_time()),
                     separators=(",", ":"), allow_nan=False).encode()
    with path.open("xb") as stream:
        stream.write(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw+b"\n")


def checked(path, files):
    raw = path.read_bytes()
    data = json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
    assert data["pins"] == pins(data["pins"])
    files.update({path, *map(Path,data["pins"])})
    return data


def replay(row, models, rates):
    body, shift, weights = models
    tape = np.array(row["tape"])
    refs = motor.arc.TRACK.references(np.array(row["ref"]), tape, np.array(row["limits"]))
    drive = SimpleNamespace(tape=tape, measured=motor.arc.TRACK.prediction(refs, weights),
                            body=body, shift=shift)
    reader = motor.Read(rates)
    for k, packet in enumerate(row["packet"]):
        reader.observe(drive,k,packet)
    return drive.tape, reader


def distinct(rows):
    seen = set()
    for row in rows:
        if row["flight"] not in seen:
            seen.add(row["flight"])
            yield row


def vectors(kind):
    """Seed a sign-symmetric exploration, with more range on elbow and wrist."""
    rng = np.random.default_rng(211000+kind)
    a = np.vstack((np.eye(5)*.10, np.eye(5)*.23,
                   rng.normal(0., [.09,.11,.13,.15,.09], size=(40,5))))
    return np.clip(np.vstack((np.zeros(5),a,-a)), -.32, .32)


def state(row):
    return {k:np.array(v) for k,v in row["state"].items()}


def practice(court, row, signal, vectors):
    """Grade a family fixed across arrivals. Only this offline teacher sees the cut."""
    batch = np.stack([motor.pulse(np.array(row["tape"]),signal,(v,v)) for v in vectors])
    s = state(row)
    a = court.native
    cut = court.body.restore(s,a,court.hand,court.long)
    engine = court.job.fork.engine.native.advance
    with patch.object(engine, "LEAD", 14):
        grade, _ = engine.extended(a,court.env[1],cut,bool(s["latch"]),batch)
    baseline = row["base"]["grades"][0]
    assert bool(grade["legal"][0]) == baseline["win"]
    np.testing.assert_array_equal(grade["approach"][0], np.array(baseline["approach"],float))
    x, y = grade["landing"][:,:2].T
    margin = np.minimum(.7625-abs(x), np.minimum(y, 1.37-y))
    return batch, grade["legal"].astype(bool), np.where(grade["legal"], np.clip(margin,0.,.35), 0.)


def sort(wins, margin, vectors):
    """Original vector must be first. Rank nominal retention before sensitivity."""
    lost = (wins[0,:,0]&~wins[:,:,0]).sum(1)
    stable = wins.all(2).sum(1)
    total = wins.sum((1,2))
    legal = wins[:,:,0].sum(1)
    return np.lexsort((np.arange(len(vectors)), np.linalg.norm(vectors,axis=1),
                       -margin.mean(1), -legal, -total, -stable, lost))


def fit(court, cases, kind):
    v = vectors(kind)
    base = [practice(court, row, signal, v) for row,signal in cases]
    batch, legal, margin = (np.stack(x) for x in zip(*base, strict=True))
    top = sort(legal.T[:,:,None],margin.T,v)[:12]
    keep = np.array([0, *[k for k in top if k]])
    check = np.stack([np.stack([old.perturb(court,state(row),b[keep],name)[:,1]
                           for name in old.SHIFTS[1:]],axis=1)
                      for (row,_),b in zip(cases,batch,strict=True)])
    wins = np.concatenate((legal[:,keep,None],check),axis=2).transpose(1,0,2)
    best = sort(wins,margin.T[keep],v[keep])[0]
    if wins[best,:,0].sum() <= wins[0,:,0].sum():
        best = 0
    assert not (wins[0,:,0]&~wins[best,:,0]).any()
    print(kind,len(cases),wins[[0,best],:,0].sum(1),wins[[0,best]].all(2).sum(1),
          wins[[0,best]].sum((1,2)),v[keep[best]],round(process_time(),2),flush=True)
    return dict(index=[r["index"] for r,_ in cases], signals=[asdict(x) for _,x in cases],
                vectors=v.tolist(), legal=legal.tolist(), margin=margin.tolist(), keep=keep.tolist(),
                wins=wins.tolist(), selected=int(best), rates=v[keep[best]].tolist())


def run():
    files = {Path(__file__), Path(motor.__file__), ROOT/"ACQUISITION.md"}
    data = checked(TRAIN,files)
    models = sample.high.load(files)
    groups = [[],[]]
    for r in distinct(data["rows"]):
        _, reader = replay(r,models,np.zeros((2,5)))
        if (s:=reader.signal) is not None and s.kind >= 0:
            groups[s.kind].append((r,s))
    print("cases",list(map(len,groups)),round(process_time(),1),flush=True)
    with match.native(files) as court:
        files.add(Path(court.job.fork.engine.native.advance.__file__))
        fits = [fit(court, group, k) for k, group in enumerate(groups)]
    save(FIT,files,fits=fits)
    save(motor.MODEL,{FIT},rates=[f["rates"] for f in fits])


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run()
