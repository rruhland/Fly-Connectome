"""CL1988. Archive measured and issued integer pitches, verify predictions on reissue."""
from pathlib import Path
from hashlib import sha256
from time import process_time
import json
import gzip
import numpy as np

from . import echo_motion_score as job
from .echo_motion_score import ROOT,motor,GROUPS,ROLES

OUT=ROOT/"results.json.gz"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def trace(name):
    return ROOT/(name+"-joints.npz")


def compact(label,record):
    raw=record["data"]
    for j,detail in enumerate(raw["summary"]):
        for name,group in detail.items():
            trials=raw["rows"][name][j]
            for k,v in job.audit.summary(trials).items():
                assert group[k]==v
    rows=[raw["rows"][k] for k in ROLES]
    obs=np.array([[[[np.add(r["error"],r["estimate"]),r["commands"]] for r in trials] for trials in both]
                  for both in rows])
    assert abs(obs).max()<127
    np.testing.assert_allclose(obs,np.rint(obs),atol=1.e-12,rtol=0.)
    x=np.rint(obs).astype(np.int8)
    assert x.shape==(len(ROLES),2,raw["n"],2,60,3)
    for i,name in enumerate(ROLES):
        w,mode,_=job.settings(name)
        m=motor.Monitor(w,raw["n"],mode)
        for j in range(2):
            m.start()
            trials=rows[i][j]
            predicted=[]
            errors=[]
            for k in range(60):
                measured,issued=x[i,j,:,:,k].astype(float).transpose(1,0,2)
                predicted.append(m.issue(issued))
                errors.append(m.measure(measured))
            np.testing.assert_array_equal(np.stack(predicted,axis=1),[r.pop("estimate") for r in trials])
            np.testing.assert_array_equal(np.stack(errors,axis=1),[r.pop("error") for r in trials])
            for r in trials:
                r.pop("commands")
    with trace(label).open("xb") as f:
        np.savez_compressed(f,joints=x)


def run():
    start=process_time()
    d=json.load(gzip.open(job.OUT))
    paths={Path(__file__),Path(job.__file__)}
    output=dict(names=ROLES,summary=d["summary"],trials={},cpu=d["cpu"])
    for label in GROUPS:
        p=ROOT/f"{label}.json.gz"
        assert d["pins"][str(p)]==digest(p)
        r=json.load(gzip.open(p))
        assert r["data"]["summary"]==d["summary"][label] and label==r["label"]
        assert all(digest(Path(k))==h for k,h in r["pins"].items())
        paths.update(map(Path,r["pins"]))
        raw=r["data"]
        record=sha256(json.dumps(raw["rows"],allow_nan=False,separators=(",",":")).encode()).hexdigest()
        compact(label,r)
        paths.add(trace(label))
        output["trials"][label]=dict(seed=raw["seed"],records=raw["rows"],sha256=record,cpu=r["cpu"])
        print(label,round(process_time()-start,2),flush=True)
    output["pins"]={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in paths}
    output["pack_cpu"]=process_time()-start
    with OUT.open("xb") as f:
        f.write(gzip.compress(json.dumps(output,separators=(",",":"),allow_nan=False).encode(),
                              compresslevel=5,mtime=0))


if __name__=="__main__":
    run()
