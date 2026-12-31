"""CL2032. Lock a paired development panel with prior-only gestures and no warmup."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from . import lateral_memory32_trial as trial
from .lateral_memory32_trial import ROOT,archive

LOCK = ROOT/"inputs.sha256"
MODES = ("prior","frozen","reverse","once","shared","drift")
SECTIONS = ("level","error")


def pins():
    files = {ROOT/x for x in ("PROTOCOL.md","COMPARE.md","roster.json.gz",
                             "pilot-level.json.gz","pilot-error.json.gz")}
    files.update(Path("scripts/continual")/f"lateral_memory32{s}.py" for s in ("","_trial","_panel"))
    for name in ("inputs.sha256","files.sha256"):
        source = archive.ROOT/name
        files.add(source)
        for line in source.read_text().splitlines():
            digest,path = line.split("  ",1)
            if sha256(Path(path).read_bytes()).hexdigest()!=digest:
                raise ValueError(path)
            files.add(Path(path))
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in sorted(files))


def rosters():
    return trial.roster(203240,60,5)


def lock():
    archive.save(ROOT/"roster.json.gz",rosters())
    with LOCK.open("x") as stream:
        stream.write(pins())


def panel(name):
    if name not in SECTIONS or LOCK.read_text()!=pins():
        raise ValueError("Changed input")
    spec = archive.load(ROOT/"roster.json.gz")
    encode = archive.last.earlier.encode
    if encode(spec)!=encode(rosters()):
        raise ValueError("Changed roster")
    for lo in range(0,60,12):
        path = ROOT/f"{name}-{lo}.json.gz"
        if path.exists():
            continue
        sl = {k:(v[lo:lo+12] if k!="seed" else v) for k,v in spec.items()}
        # 12 histories repeat the 6-group sign pattern twice, preserving parity.
        result = trial.play(sl,MODES,bias=name=="error")
        archive.save(path,dict(start=lo,lock=sha256(LOCK.read_bytes()).hexdigest(),**result))


def assemble(name):
    if name not in SECTIONS or LOCK.read_text()!=pins():
        raise ValueError("Changed input")
    games = {k:[] for k in MODES}
    cpu = calls = 0
    for lo in range(0,60,12):
        data = archive.load(ROOT/f"{name}-{lo}.json.gz")
        if (data["start"]!=lo or tuple(data["games"])!=MODES or data["bias"]!=(name=="error")
                or data["choice"]!="drift" or data["lock"]!=sha256(LOCK.read_bytes()).hexdigest()):
            raise ValueError("Changed output")
        cpu += data["cpu"]
        calls += data["calls"]
        for k,v in data["games"].items():
            assert len(v)==12 and all(len(h)==5 for h in v)
            games[k].extend(v)
    return dict(roster=archive.load(ROOT/"roster.json.gz"),cpu=cpu,calls=calls,games=games)


if __name__=="__main__":
    for arg in sys.argv[1:]:
        lock() if arg=="lock" else panel(arg)
