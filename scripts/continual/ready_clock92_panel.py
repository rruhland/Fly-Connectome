"""CL2092. Rerun simulated releases at independent actuator and observation clocks."""
import argparse
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from . import ready_clock92_stream as sim, joint_clock87_panel as source
from . import ready_transfer85_cli as old
from .ready_clock92_stream import active,physics

ROOT = Path("artifacts/cl2092_ready_clock")
PROGRAM = Path("artifacts/cl2085_ready_transfer/ready-transfer.pyz")
MODES = {"proxy":("batch","roll","skip","paced","receipt","ready","frozen"),
         "mjpg":("batch","roll","ready","frozen")}
ROOMS = {"proxy":8,"mjpg":2}
SOURCES = ["scripts/bouncing/"+p+".py" for p in ("attempt","desk","practice","ready","ready_views",
              "sandbox_stream","console")]
SOURCES += ["scripts/continual/bounce_"+x+".py" for x in ("pipeline","arrival","desk")]
SOURCES += [sim.SOURCE+x for x in ("attempts.csv","readings.csv","optical.csv","README.md")]


def settings():
    assert sha256(PROGRAM.read_bytes()).hexdigest()=="06ee032139d6f683c13e6721c5107db851db1f6da7be925563ac56a9ab3c1e89"
    assert sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest()=="a6ab99a74e89e7981368798e9394d98560e3e1ae465aa2a418a07afa22516f72"
    return old.contents(PROGRAM)[0]


def pins():
    files = {ROOT/"PROTOCOL.md",PROGRAM,Path(__file__),physics.CPP,
             *[Path(m.__file__) for m in (physics,sim,active,sim.pairing,old,active.policy,source,
                    active.reader,active.base,active.policy.audit,sim.images,sim.images.cam)]}
    return dict(local=source.delivery.pins(files),
                upstream={p:sha256(sim.blob(p)).hexdigest() for p in SOURCES},commit=active.reader.PIN)


def study(mode,i,model,checks):
    if mode not in MODES or i not in range(ROOMS[mode]):
        raise ValueError("Unknown camera or room")
    p,camera,_ = source.play.practice.prepare(mode+"-same",i)
    groups = {k:[] for k in MODES[mode]}
    memory = {k:active.Curve() for k in groups}
    scenes = {k:[] for k in ("still","carry")} if mode=="mjpg" and i==0 else {}
    renders = 0
    for j,v in enumerate(p):
        cache = {}
        for k in groups:
            curve = memory[k]
            key = "ready" if k=="frozen" else k,curve
            if key not in cache:
                cache[key] = sim.play(v,camera(j),key[0],j,model,curve)
                renders += 1
            row,learned = cache[key]
            memory[k] = curve if k=="frozen" else learned
            groups[k].append(dict(row,i=i,j=j,before=asdict(curve),after=asdict(memory[k])))
        if not j:
            assert groups["ready"][0]["record"]==groups["frozen"][0]["record"]
        for k,rows in scenes.items():
            result,_ = sim.play(v,camera(j),"ready",j,model,active.Curve(),scene=k)
            assert not (result.get("record") or {}).get("active")
            rows.append(result)
            renders += 1
        if mode=="mjpg":
            print(mode,i,j,"complete",renders,flush=True)
    return dict(groups=groups,scenes=scenes,renders=renders,pins=checks,mode=mode,i=i)


def main():
    import cv2
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=list(MODES))
    parser.add_argument("--record",action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Require assertions")
    model = settings()
    checks = pins()
    for i in range(ROOMS[args.mode]):
        start = process_time()
        path = ROOT/f"{args.mode}-{i}.json.gz"
        d = study(args.mode,i,model,checks)
        encoded = json.dumps(d,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
        if args.record and not path.exists():
            with path.open("xb") as f:
                f.write(gzip.compress(encoded,mtime=0))
        assert gzip.decompress(path.read_bytes())==encoded,path
        print(args.mode,i,d["renders"],round(process_time()-start,2),flush=True)


if __name__=="__main__":
    main()
