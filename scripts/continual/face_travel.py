"""CL1886. Distinguish ball image displacement from inferred face movement."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import numpy as np

from . import desk_deadline as before, desk_deadline_clock as clock, short_flight_score as short
from .desk_deadline import data, skill, pair, films, sessions

ROOT = Path("artifacts/cl1886_face_travel")
RESULT = ROOT/"results.json.gz"
ENC = data.lens.DESK.replace("optical.csv","readings.csv")


def shift(times,q,stamps):
    times = np.asarray(times)
    if len(q)!=len(times) or len(times)<2 or not np.all(np.diff(times)>0):
        raise ValueError("Need ordered paired encoders")
    if stamps[0]<times[0] or stamps[1]>times[-1]:
        return None
    y = skill.target(np.asarray(q))[:,0]/20.
    a,b = np.interp(stamps,times,y)
    return b-a


def measure(series,t,q,exact=None):
    v = series.endpoint(True)
    if v is None:
        return None
    stamps = np.array([v["first"],v["second"]])
    v["arm"] = {str(age):shift(t,q,stamps-age) for age in before.AGES}
    if exact is not None:
        v["arm"]["mid"] = shift(t,q,[m["mid"] for m in exact["kept"][:2]])
        x = {p.stamp:series.ball[p.slot] for p in series.frames}
        v["ball"] = x[stamps[1]]-x[stamps[0]]
        v["face"] = v["ball"]-v["drift"]
    return v


def simulated(row,r,cost):
    receipts, = cost["receipts"]
    exact = clock.simulation(row,r,receipts)
    if not row["activated"]:
        return exact,None
    timeline = r["trace"][16:]
    times = [1000*(p["obs"]["now"]-exact["origin"]) for p in timeline]
    degrees = np.array([p["measured"][1:4] for p in timeline])
    q = skill.STEP*np.floor(.5+degrees/skill.STEP)
    return exact,measure(data.simulation(r["detections"]),times,q,exact)


def summary(rows,k):
    paired = [v for v in rows if v is not None and v["arm"][k] is not None]
    orig = np.array([v["drift"] for v in paired])
    arm = np.array([v["arm"][k] for v in paired])
    out = dict(total=len(rows),pairs=sum(v is not None for v in rows),available=len(paired))
    if not paired:
        return out
    for name,a in (("original",orig),("corrected",orig+arm),("opposite",orig-arm)):
        s = out[name] = dict(median=np.median(a),positive=(a>0).sum())
        if "ball" in paired[0]:
            ball = np.array([v["ball"] for v in paired])
            err = abs(a-ball)
            s.update(mae=err.mean(),worst=err.max(),worse=(err>abs(orig-ball)+1.e-9).sum(),
                     improved=(err<abs(orig-ball)-1.e-9).sum(),median_ball=np.median(ball))
    return out


def main():
    files = [ROOT/"PROTOCOL.md",Path(__file__),before.RESULT,short.RESULT,before.bench.BANK,
             *(Path(m.__file__) for m in (before,clock,data,data.lens,data.obs,data.model,skill,short,short.study))]
    pins = {}
    blob = subprocess.check_output(["git","show",ENC])
    pins[ENC] = sha256(blob).hexdigest()
    readings = list(csv.DictReader(blob.decode().splitlines()))
    groups = {"desk":[]}
    for key,s in data.desk(pins):
        enc = [row for row in readings if int(row["id"])==key]
        t = [float(v["read_ms"]) for v in enc]
        q = [[float(v[f"enc_{j}_deg"]) for j in ("shoulder","elbow","wrist")] for v in enc]
        groups["desk"].append(dict(seed=key,measurement=measure(s,t,q)))
    d = pair.read(before.RESULT)["groups"]
    d["short"] = [r["visual"] for r in pair.read(short.RESULT)["rows"]]
    paths = dict(earlier=[Path(a["file"]) for a in pair.read(before.bench.BANK)["records"]],
                 fresh=[before.study.path(i,"online") for i in range(24)],
                 short=[short.study.path(i,"online") for i in range(24)])
    exposure = {}
    for name,records in paths.items():
        groups[name] = []
        check = []
        for row,path in zip(d[name],records,strict=True):
            cost = path.with_name("cost-"+path.name.removesuffix(".gz"))
            files.extend([path,cost])
            proof = json.loads(cost.read_bytes())
            assert proof["pins"][str(path)]==sha256(path.read_bytes()).hexdigest()
            film, = pair.read(path)
            receipt,analysis = simulated(row,film,proof)
            check.append(receipt)
            groups[name].append(dict(seed=row["seed"],measurement=analysis))
        exposure[name] = clock.summary(check,"kept")
    stats = {name:{key:summary([r["measurement"] for r in cases],key)
                   for key in (("10","40","70") if name=="desk" else ("10","40","70","mid"))}
             for name,cases in groups.items()}
    sessions.base.write(RESULT,dict(groups=groups,stats=stats,exposure=exposure,cpu=pair.cpu(),
                                    pins=films.src.pins(files)|pins))


if __name__=="__main__":
    main()
