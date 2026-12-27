"""CL1934. Paired simulation practice then only the chosen public report."""
from pathlib import Path
from hashlib import sha256
import gzip
import json
from time import process_time
import numpy as np
from . import chosen_credit as learner, recognize_motion_report as score
from .recognize_motion_report import ROLES,SERIES

ROOT = Path("artifacts/cl1934_chosen_credit")
RESULT = ROOT/"results.json.gz"
TARGET = ROOT.parent/"cl1925_switch_evidence"
MODES = ("online","frozen","empty","latest","wrong","pooled","reset","truth","cold",*ROLES)


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def collect(folder,paths):
    filename = folder/"results.json.gz"
    paths.append(filename)
    rows = read(filename)["rows"]
    public = {}
    for r in rows:
        key = (r["panel"],r["i"])
        samples = []
        for k in ROLES:
            p = folder/k/r["panel"]/("active-%s.json.gz"%r["i"])
            paths.append(p)
            a, = read(p)
            x = learner.features(a["trace"],a["detections"])
            samples.append(dict(x=x,**learner.evidence(a["detections"],a["trace"])))
        assert samples[0]["x"]==samples[1]["x"]
        public[key] = samples
    return {(r["panel"],r["i"]):r for r in rows},public


def order(series):
    return [(SERIES[int(series.startswith("speed"))^int(series.endswith("first") and i%6 in (2,3))],i)
            for i in range(24)]


def practice(public):
    x,y = [],[]
    for series in SERIES:
        for role in range(2):
            for key in order(series):
                if key[1]%6==0:
                    memory = learner.material.Memory()
                pair = public[key]
                d = learner.descriptor(pair[role]["x"],memory)
                if d is not None:
                    x.append(d)
                    y.append([a["credit"] for a in pair])
                memory.update(pair[role]["contrast"])
    return learner.fit(x,y)


def choose(keys,rows,public,prior,mode):
    path = []
    for key in keys:
        i = key[1]
        if i%6==0:
            memory = learner.material.Memory()
            update = learner.Update()
        # Both share the first forecast, verified above before any outcome.
        z = learner.descriptor(public[key][0]["x"],memory,mode in ("empty","reset","cold"))
        base = learner.predict(None if mode=="cold" else prior,z)
        active = mode not in (*ROLES,"reset","frozen")
        values = base+update.forecast() if active else base
        j = ROLES.index(mode) if mode in ROLES else int(values[1]>values[0])
        selected = public[key][j]
        record = rows[key][ROLES[j]]
        label = record["n"] if mode=="truth" else selected["credit"]
        if z is not None and active:
            update.learn(j,label-base[j],mode)
        memory.update(selected["contrast"])
        path.append(dict(i=i,j=j,n=record["n"],floor=record["floor"],credit=selected["credit"],
                         value=values,base=base,input=z))
    return path


def main():
    files = [ROOT/"PROTOCOL.md",Path(__file__),*(Path(m.__file__) for m in
             (learner,learner.optical,learner.optical.arc,learner.material,score))]
    _,examples = collect(score.ROOT,files)
    prior = practice(examples)
    rows,public = collect(TARGET,files)
    outcomes = np.array([[r[k]["n"] for k in ROLES] for r in rows.values()])
    observed = np.array([[v["credit"] for v in pair] for pair in public.values()])
    report,paths = {},{}
    for series in SERIES:
        keys = order(series)
        report[series],paths[series] = {},{}
        for mode in MODES:
            path = choose(keys,rows,public,prior,mode)
            s = score.summarize([rows[key] for key in keys],path)
            predicted = np.array([t["value"] for t in path])
            true = np.array([[rows[key][k]["n"] for k in ROLES] for key in keys])
            s.update(mae=np.abs(predicted-true).mean(),by_setup=np.array([t["n"] for t in path]).reshape(4,6).sum(1),
                     prior_mae=np.abs(np.array([t["base"] for t in path])-true).mean(),
                     wrong=sum(int(t["n"]<max(v)) for t,v in zip(path,true,strict=True)))
            report[series][mode],paths[series][mode] = s,path
    out = dict(report=report,paths=paths,prior=prior,outcomes=outcomes,observed=observed,
               pins={str(p):sha256(p.read_bytes()).hexdigest() for p in files},cpu=process_time())
    with RESULT.open("xb") as f:
        f.write(gzip.compress(json.dumps(out,default=lambda t:t.tolist(),allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    main()
