"""CL2113. Matched direct stroke grading without changing the archived public prefix."""
from pathlib import Path
import sys
from time import process_time
import numpy as np

from . import high_drive113_skill as skill, high_drive113_cases as archive
from .high_drive113_cases import ROOT, TRAIN, VALID, checked, save, fit, match, old

OUT = {"practice":ROOT/"checks.json.gz","validation":ROOT/"transfer.json.gz"}


def probe(court,r,weights):
    f,ref,lim = r["f"],r["ref"],r["limits"]
    held = np.array(r["tape"])
    new = skill.respond(weights,f,ref,r["packet"][0],held[0],lim)
    arms = {"held":match.env.fixed(held)}
    if new is not None:
        arms["drive"] = match.env.fixed(new)
    state = fit.state(r)
    proof = court.run(state,arms,heights=(0.,))
    assert proof["held"]["grades"][0] == r["base"]
    change = None
    if new is not None:
        change = int(np.flatnonzero(np.any(held!=new,axis=1))[0])
        n = min(int(np.ceil(u["grades"][0]["approach"][0]*60.)) for u in proof.values())
        assert change < n
        old.shadow.measure(court,state,proof,n)
    tapes = np.array([u["tape"] for u in proof.values()])
    checks = np.stack([old.perturb(court,state,tapes,name) for name in old.SHIFTS],axis=1)
    for u,c in zip(proof.values(),checks,strict=True):
        g = u["grades"][0]
        assert c[0].tolist() == [g["hit"],g["win"]]
        u["checks"] = c.tolist()
    return dict(index=r["index"],flight=r["flight"],fault=r["fault"],change=change,results=proof)


def run(stage):
    path = {"practice":TRAIN,"validation":VALID}[stage]
    files = {Path(__file__),Path(archive.__file__),Path(old.shadow.__file__)}
    if stage=="validation":
        lock = ROOT/"LOCK.md"
        expected = {s[66:]:s[:64] for s in lock.read_text().splitlines() if s[64:66]=="  "}
        assert len(expected)>=4 and fit.pins(expected)==expected
        files.add(lock)
    weights = skill.load(files)
    source = checked(path,files)
    checked(skill.MODEL,files)
    rows = []
    with match.native(files) as court:
        files.add(Path(court.job.fork.engine.native.advance.__file__))
        for r in source["rows"]:
            u = probe(court,r,weights)
            rows.append(u)
            if u["change"] is not None:
                print(u["index"]," ".join("".join("+" if w else "-" for _,w in a["checks"])
                     for a in u["results"].values()),round(process_time(),1),flush=True)
    save(OUT[stage],files,rows=rows,shifts=list(old.SHIFTS))


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run(sys.argv[1])
