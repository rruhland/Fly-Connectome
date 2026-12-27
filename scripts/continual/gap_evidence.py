"""CL1919. Measure information loss when only relative camera traces were saved."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time
import numpy as np
from . import desk_landmarks as lens, rebound_curve as reader, recognize_motion_report as study
from . import opening_replay as arm

ROOT = Path("artifacts/cl1919_gap_evidence")
RESULT = ROOT/"results.json.gz"
TYPES = ("full","static","10","40","70")
ENC = lens.DESK.replace("optical.csv","readings.csv")


def reduce_marks(marks,clock,enc,kind):
    if not marks:
        return None
    if kind not in TYPES[1:] or len(clock)<2 or not np.all(np.diff(clock)>0):
        raise ValueError("Expected relative view and ordered encoder reads")
    stamps = np.array([x[0] for x in marks])
    if not np.all(np.diff(stamps)>0.) or any(t>r+1.e-6 for t,r,_ in marks):
        raise ValueError("Unavailable or unordered frame")
    z = (np.asarray(enc)-enc[0])@arm.LEVER
    face = np.zeros(len(stamps)) if kind=="static" else np.interp(stamps-float(kind),clock,z)
    # Supply only the already-known held scale to the shared extractor.
    # The constant scale rows all precede its -100 ms cutoff.
    points = [dict(gate=dict(verified=False,read=-1.),ball=[0,0,20.],face=[0,0]) for _ in range(5)]
    for (t,r,gap),q in zip(marks,face,strict=True):
        points.append(dict(gate=dict(stamp=t/1000.,read=r/1000.,verified=r>=0.),
                           face=[0,-q],ball=None if gap is None else [0,-q-20.*gap,20.]))
    return reader.lesson(reader.contacts(points))


def generated(film):
    held = []
    marks = []
    for d in film["detections"]:
        if d["gate"]["verified"]:
            start = d["gate"]["read"]
            break
        if len(held)<5:
            if d["ball"] and d["face"]:
                held.append(d["ball"][2])
            else:
                held.clear()
    assert len(held)==5
    for d in film["detections"]:
        g = d["gate"]
        if g["read"]<start-.1:
            continue
        gap = (d["face"][1]-d["ball"][1])/np.median(held) if d["ball"] and d["face"] else None
        marks.append(((g["stamp"]-start)*1000,(g["read"]-start)*1000,gap))
    trace = [z for z in film["trace"] if z["obs"]["now"]>=start]
    return marks,np.array([(z["obs"]["now"]-start)*1000 for z in trace]),np.array([z["encoder"] for z in trace])


def desk(files):
    def read(key):
        raw = subprocess.check_output(["git","show",key])
        files[key] = sha256(raw).hexdigest()
        return list(csv.DictReader(raw.decode().splitlines()))
    observations,readings = read(lens.DESK),read(ENC)
    for i in range(51,59):
        batch = [r for r in observations if int(r["id"])==i]
        marks = [(float(r["frame_ms"]),float(r["read_ms"]),float(r["gap_r"])
                  if r["face"]=="1" and r["gap_r"] and r["dx_r"] else None) for r in batch]
        rows = [r for r in readings if int(r["id"])==i]
        clock = np.array([float(r["read_ms"]) for r in rows])
        enc = np.array([[float(r["enc_"+k+"_deg"]) for k in ("shoulder","elbow","wrist")] for r in rows])
        yield i,(marks,clock,enc)


def digest(view):
    marks,_,_ = view
    steps = np.diff([t for t,r,x in marks])
    return dict(n=len(marks),visible=sum(g is not None for t,r,g in marks),long=sum(steps>45.),
                step=np.median(steps),**{k:reduce_marks(*view,k) for k in TYPES[1:]})


def evaluate(lookup,mode,ref):
    results = {}
    for name,episode in ref["paths"].items():
        offers = [lookup[k,i] for i,k in enumerate(episode["laws"])]
        rows = [dict(r,**{key:dict(r[key],lesson=r[key]["view"][mode]) for key in study.ROLES})
                for r in offers]
        trace = sum([study.run(rows[i:i+6],"carry") for i in range(0,24,6)],[])
        old = episode["paths"]["carry"]
        if mode=="full":
            assert trace==old
        change = [t["i"] for s,t in zip(old,trace,strict=True) if s["j"]!=t["j"]]
        diff = [abs(t["estimate"]-s["estimate"]) for s,t in zip(old,trace,strict=True) if t["i"]%6]
        results[name] = dict(trace=trace,changed=change,difference=np.mean(diff),stats=study.summarize(rows,trace))
    return results


def main():
    files = {}
    archive = {i:digest(view) for i,view in desk(files)}
    data,ref = [json.loads(gzip.decompress(p.read_bytes())) for p in (study.RESULT,study.REPORT)]
    paths = [ROOT/"PROTOCOL.md",Path(__file__),study.RESULT,study.REPORT,
             *(Path(m.__file__) for m in (lens,reader,study,arm,reader.arc_balance,reader.arc_balance.arc))]
    examples,lookup = [],{}
    for row in data["rows"]:
        k,i = row["panel"],row["i"]
        lookup[k,i] = row
        for role in study.ROLES:
            path = study.ROOT/role/k/f"active-{i}.json.gz"
            paths.append(path)
            film, = json.loads(gzip.decompress(path.read_bytes()))
            view = digest(generated(film))
            view["full"] = row[role]["lesson"]
            row[role]["view"] = view
            examples.append(dict(panel=k,i=i,role=role,**view))
    report = {mode:evaluate(lookup,mode,ref) for mode in TYPES}
    files.update({str(p):sha256(p.read_bytes()).hexdigest() for p in paths})
    out = dict(desk=archive,examples=examples,report=report,pins=files,cpu=process_time())
    with RESULT.open("xb") as f:
        f.write(gzip.compress(json.dumps(out,allow_nan=False,default=lambda x:x.tolist()).encode(),mtime=0))


if __name__=="__main__":
    main()
