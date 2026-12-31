"""CL2020. Freeze full matched development histories before scoring."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

from . import joint_reserve_session as session
from .joint_reserve_session import ROOT, archive

LOCK = ROOT/"inputs.sha256"
BASE = ("prior","initial","frozen","once","wrong","shoulder")
MODES = dict(weak=(*BASE,"sparse"),ordinary=BASE,change=BASE)


def plain(seed,n,t,groups):
    data = archive.last.pilot.settings(seed,n,t,groups)
    data.pop("error")
    return data


def rosters():
    groups = ("weak","slow_weak")
    weak = session.trial.baseline.roster(202040,36,5,groups)
    ordinary = plain(202042,30,5,archive.last.GROUPS)
    swap = plain(202044,16,9,groups)
    rng = np.random.default_rng(202045)
    for i,p in enumerate(swap["params"]):
        p[:,106] = -1. if i%4<2 else 1.
        p[3:6,106] *= -1.
        if i>=8:
            p[3:6,109] = rng.uniform(.70,.78)
    return dict(weak=weak,ordinary=ordinary,change=swap)


def pins():
    paths = {ROOT/f for f in ("PROTOCOL.md","CREDIT.md","SPARSE.md","COMPARE.md","fit.npz",
                              "credit.npz","response.npz","pilot.json.gz","pilot-report.json.gz",
                              "association.json.gz","association-report.json.gz","roster.json.gz")}
    paths.update(Path("scripts/continual")/f"joint_reserve{s}.py" for s in
                 ("","_fit","_trial","_pilot","_association","_credit","_learn","_session",
                  "_analysis","_panel"))
    for src in ("inputs.sha256","files.sha256"):
        source = archive.ROOT/src
        paths.add(source)
        for line in source.read_text().splitlines():
            digest,path = line.split("  ",1)
            if sha256(Path(path).read_bytes()).hexdigest()!=digest:
                raise ValueError(path)
            paths.add(Path(path))
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in sorted(paths))


def lock():
    archive.save(ROOT/"roster.json.gz",rosters())
    with LOCK.open("x") as stream:
        stream.write(pins())


def play(name):
    if LOCK.read_text()!=pins():
        raise ValueError("Changed inputs")
    spec = archive.load(ROOT/"roster.json.gz")[name]
    encode = archive.last.earlier.encode
    if encode(spec)!=encode(rosters()[name]):
        raise ValueError("Changed roster")
    out = ROOT/f"{name}.json.gz"
    if out.exists():
        raise FileExistsError(out)
    result = session.play(spec,MODES[name])
    archive.save(out,dict(name=name,lock=sha256(LOCK.read_bytes()).hexdigest(),**result))


if __name__=="__main__":
    for arg in sys.argv[1:]:
        lock() if arg=="lock" else play(arg)
