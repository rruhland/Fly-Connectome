"""Recount CL2115 outcomes and verify inputs without importing a simulator."""
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT=Path("artifacts/cl2115_grip_cycle")
HISTORY=Path("artifacts/cl2111_reversal/height-160.json.gz")


def read(path,pins):
    reader=gzip.open if path.suffix==".gz" else open
    with reader(path,"rb") as stream:
        data=json.load(stream)
    for file,expected in data.get("pins",{}).items():
        if file in pins and pins[file]!=expected:
            raise ValueError("Conflicting evidence for "+file)
        pins[file]=expected
    return data


def counts(rows):
    def scope(field):
        return [[sum(r.get(field,[0,0])[a]>=n for r in rows) for n in (1,2,3,4,8)]
            for a in (0,1)]
    return {key:scope(key) for key in ("expiry","brake","all","lag") if key in rows[0]}


def failures(rows):
    pairs=[r for r in rows if r["combined"]==2]
    actual=[r for r in pairs if len(r["clearance"])>=4]
    short=[r for r in rows if r["combined"]==1 and len(r["clearance"])>=3]
    return dict(pairs=len(pairs),short=len(short),
        third_late=sum(r["hits"][2][0]<=.05 for r in short),
        third_high=sum(r["hits"][2][1]>=.045 for r in short),
        fourth=len(actual),fourth_late=sum(r["hits"][3][0]<=.05 for r in actual),
        fourth_high=sum(r["hits"][3][1]>=.045 for r in actual),
        fourth_median_speed=median(r["hits"][3][0] for r in actual),
        fourth_median_common=median(r["clearance"][3][1] for r in actual))


def movement(rows):
    def metric(key):
        a,b=([r[arm][key] for r in rows] for arm in ("passive","counter"))
        return dict(medians=[median(a),median(b)],maxima=[max(a),max(b)],
            reduced=sum(x>y for x,y in zip(a,b)),halved=sum(x>=2*y for x,y in zip(a,b)))
    return {key:metric(key) for key in ("whole","held","hold_after_last","peak_joint")}


def results():
    pins={}
    origin=read(HISTORY,pins)
    measurements={}
    for file in sorted(ROOT.iterdir()):
        if file.suffix in (".gz",".json") and file.name!="report.json":
            measurements[file.name.split(".")[0]]=read(file,pins)
    for f,want in sorted(pins.items()):
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=want:
            raise ValueError("Evidence changed at "+f)
    names=("public","loaded-001","response","ordinary","images","marks","optics","brake")
    cpu={j:measurements[j]["cpu"] for j in names}
    cpu.update({key:measurements["summary"][key] for key in ("search","replay")})
    motion=[r for v in measurements["brake"]["rows"].values() for r in v]
    optical=measurements["images"]["optics"]
    public=measurements["public"]["tools"]
    reads=sum(v["reads"] for v in public.values())+measurements["images"]["scores"]["reads"]
    loaded={}
    for key in ("000","001"):
        d=measurements["loaded-"+key]
        loaded[key]=counts(d["diagnostics"])
        reads+=d["detail"]["reads"]
    return dict(earlier=failures(origin["groups"]["carry"]),
        loaded=loaded,ordinary={k:counts(v) for k,v in measurements["ordinary"]["groups"].items()},
        factorial={k:counts(v) for k,v in measurements["response"]["rows"].items()},
        motions=movement(motion),nuisance_false=[sum(optical[k][j]["binary"]["each"]["wrong"]
            for k in ("rigid","mild","strong")) for j in (0,1)],
        reads=reads,pins_checked=len(pins),cpu=cpu,total_cpu=sum(cpu.values()))


if __name__=="__main__":
    path=ROOT/"report.json"
    data=results()
    if path.exists():
        assert json.loads(path.read_bytes())==data
    else:
        with path.open("x") as f:
            json.dump(data,f,allow_nan=False,indent=2)
            f.write("\n")
    print(data["pins_checked"],data["reads"],data["total_cpu"])
