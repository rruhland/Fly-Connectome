"""CL1992. Frozen predeclared comparisons on public responsive observations."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time

from . import edge_return_live as live, edge_return_panels as setup
from . import speed_curve_score as previous

ROOT = live.ROOT
STUDIES = {
    "steady": ("sense","curve","guard","broad","start","static","tilt","side","invert",
               "tilt_flip","side_flip","freeze","freeze_gain","freeze_rate","uncertain"),
    "earlier": ("sense","curve","guard","static"),
    "pressure": ("sense","curve","guard","static","tilt","side","invert","side_flip","uncertain"),
    "switch": ("sense","curve","guard","static","freeze","freeze_gain"),
    "images": ("sense","curve","static")
}
PRIMARY = "sense"
OLD = previous.ROOT/"steady.json.gz"
ANGLE = Path("artifacts/cl1994_ready_orientation/sensor.sha256")
LOCK = ROOT/"inputs.sha256"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs():
    paths = [Path(__file__),ANGLE,OLD,previous.ROOT/"inputs.sha256",previous.ROOT/"losses.json"]
    files = ("PROTOCOL.md","EVIDENCE.md","PRACTICE.md","COMPARE.md","evidence.json.gz",
             "guard.json.gz","practice.json.gz","pilot.json.gz","sweep.npz","pilot206.npz",
             "paired.json.gz")
    paths.extend(ROOT/f for f in files)
    paths.extend(live.pilot.train.archive(k) for k in ("all","tilt"))
    sources = ("","_guard","_evidence","_bank","_records","_shift","_practice","_fit",
               "_session","_pilot","_live","_panels")
    paths.extend(Path(__file__).with_name(f"edge_return{k}.py") for k in sources)
    archive = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in paths}
    for manifest in (ANGLE, previous.ROOT/"inputs.sha256"):
        for line in manifest.read_text().splitlines():
            h,path = line.split("  ",1)
            if digest(Path(path))!=h:
                raise ValueError(path)
            archive[path] = h
    return dict(sorted(archive.items()))


def lock():
    pins = inputs()
    with LOCK.open("x") as stream:
        for name,h in pins.items():
            print(f"{h}  {name}",file=stream)


def earlier(worlds,games):
    source = live.records.bank.read(OLD)
    assert source["worlds"]==json.loads(json.dumps(worlds))
    for a,b in zip(games["curve"],source["games"]["curve"],strict=True):
        for x,y in zip(a,b,strict=True):
            for k in ("command","active","hits","power","strict","start","end","coast",
                      "measured","issued","before","after","estimate","reading","weights"):
                assert json.loads(json.dumps(x[k]))==y[k],k


def run(name):
    start = process_time()
    expected = dict((p,h) for h,p in (line.split("  ",1) for line in LOCK.read_text().splitlines()))
    if inputs()!=expected:
        raise ValueError("Input manifest mismatch")
    modes = STUDIES[name]
    if (ROOT/f"{name}.json.gz").exists():
        raise FileExistsError(name)
    worlds = setup.roster(name)
    print(name,len(worlds),modes,flush=True)
    gate = "cross" if name=="images" else "paired"
    games,n = live.play(worlds,modes,gate=gate)
    meta = list(map(live.prior.old.meta,worlds))
    if name=="earlier":
        earlier(meta,games)
    results = {}
    for k,g in games.items():
        results[k] = previous.summary(g,worlds)
        a = results[k]["all"]
        print(k,a["armed"],a["powers"],a["runs"],a["total50"],a["strict"],
              round(a["coast"],2),flush=True)
    record = dict(name=name,trials=n,worlds=meta,games=games,summary=results,pins=expected,
                  cpu=process_time()-start)
    live.records.save(name,record)


if __name__=="__main__":
    for panel in sys.argv[1:]:
        lock() if panel=="lock" else run(panel)
