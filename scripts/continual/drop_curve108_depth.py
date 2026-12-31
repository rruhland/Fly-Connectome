"""Held-out depth contrasts and ordinary file decoding."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
import json
import subprocess
import sys
import zipfile

from . import drop_curve108_panel as panel, drop_curve108_guard as guard
from .drop_curve108_panel import ROOT, pin, physics, sim, reader, settings

PLAN = ROOT/"DEPTH.md"
LOCK = ROOT/"depth_manifest.json"
APP = ROOT/"passive-rebound.pyz"


def roster():
    variants = ["disk","both","v-21","v21","v-14","v14","v-7","v7","x-35","x35"]
    for i in range(16):
        for j,test in enumerate(variants):
            yield dict(i=i,test=test,level=(.60,.63,.66,.69)[i%4],drag=(0.,.115,.145)[i%3],
                       name="both" if test=="both" else "disk",render=i<4 and j<4,seed=210806)


def portable():
    pilot = sim.read(ROOT/"pilot.json.gz")
    demo = {name:[r["record"] for r in pilot["rows"] if r["kind"]=="mjpg" and
                  r["name"]==name] for name in ("constant","speed")}
    files = dict(__main__=Path(guard.__file__),drop_curve108=Path(reader.__file__),
                 desk_marks=sim.court.CPP.with_name("desk_marks.py"),rebound_pair=Path(reader.wait.__file__))
    with zipfile.ZipFile(APP,"x") as app:
        for name,p in files.items():
            app.writestr(zipfile.ZipInfo(name+".py"),p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
        app.writestr(zipfile.ZipInfo("demo.json"),json.dumps(demo).encode(),compress_type=zipfile.ZIP_DEFLATED)
    result = json.loads(subprocess.check_output([sys.executable,"-I","-S","-B",str(APP),"--demo"]))
    assert result["simulated"]=={k:guard.review(v)["summary"] for k,v in demo.items()}
    with (ROOT/"demo.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


def manifest():
    deps = {Path(__file__),Path(guard.__file__),PLAN,panel.LOCK,APP,ROOT/"demo.json",ROOT/"pilot.json.gz"}
    with LOCK.open("x") as f:
        json.dump(dict(roster=list(roster()),pins=pin(deps)),f,indent=1)
        f.write("\n")


def locked():
    for p in (panel.LOCK,LOCK):
        data = json.loads(p.read_bytes())
        assert pin(map(Path,data["pins"])) == data["pins"]
    return data


def sample(spec,j,kind):
    depth = shift = 0.
    if j%3==2:
        test = spec["test"]
        if test.startswith("v"):
            depth = int(test[1:])*.01
        if test.startswith("x"):
            shift = int(test[1:])*.001
    with physics(spec["drag"],depth):
        samples,view = sim.drop(spec["seed"],spec["i"],j,settings(spec["name"],spec["level"]),shift=shift)
    h = sim.court.contacts(samples)
    return dict(record=sim.record(samples,view,kind),hit=h[0].tolist() if len(h) else None)


def run(kind):
    import cv2
    cv2.setNumThreads(1)
    t = process_time()
    groups = []
    for spec in locked()["roster"]:
        if kind=="mjpg" and not spec["render"]:
            continue
        rows = [sample(spec,j,kind) for j in range(15)]
        # Store the reviewed evidence and clean answers without a second large mark archive.
        records = [x["record"] for x in rows]
        groups.append(dict(spec=spec,target=panel.target(spec),hits=[x["hit"] for x in rows],
               original=reader.review(records)["summary"],guarded=guard.review(records)["summary"]))
        if len(groups)%4==0 and kind=="mjpg":
            print(kind,len(groups),round(process_time()-t,2),flush=True)
    sim.store(ROOT/f"depth_{kind}.json.gz",dict(groups=groups,cpu=process_time()-t,pins=pin({LOCK})))


def movies():
    import cv2
    cv2.setNumThreads(1)
    locked()
    t = process_time()
    results = {}
    for name in ("constant","speed"):
        with TemporaryDirectory() as folder:
            paths = []
            for j in range(15):
                samples,(seed,lens,cfg) = sim.drop(210805,0,j,settings(name,.63))
                cfg = replace(cfg,period_s=1/30,jitter_s=0.,skip_probability=0.,drop_probability=0.)
                path = Path(folder)/f"drop{j}.avi"
                movie = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),30.,(640,480))
                try:
                    assert movie.isOpened()
                    sim.record(samples,(seed,lens,cfg),"mjpg",save=lambda t,im:movie.write(im))
                finally:
                    movie.release()
                paths.append(path)
            assert sum(p.stat().st_size for p in paths)<100*1024**2
            output = subprocess.check_output([sys.executable,"-B",str(APP),*map(str,paths)])
            result = json.loads(output)
            assert len(result["rows"])==15
            results[name] = result
            print(name,result["summary"]["status"],result["summary"]["counts"],flush=True)
    sim.store(ROOT/"avi.json.gz",dict(results=results,cpu=process_time()-t,pins=pin({LOCK})))


if __name__=="__main__":
    for op in sys.argv[1:]:
        if op=="build":
            portable()
            manifest()
        elif op=="avi":
            movies()
        elif op in ("proxy","mjpg"):
            run(op)
        else:
            raise ValueError(op)
