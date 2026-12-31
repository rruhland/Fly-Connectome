"""CL1985. Independent actuator practice sources and public target observations."""
from pathlib import Path
import csv
import gzip
from hashlib import sha256
import io
import json
import subprocess

import numpy as np

from . import directional_response as desk,echo_rate as law

ROOT=Path("artifacts/cl1985_echo_rate")
PLAN=ROOT/"PROTOCOL.md"
CACHE=Path("/workspace/.cache/tt-data")
LARGE="so101-mjlab-f49feb12.json"
SMALL=("servo_20261106_184915.npz","servo_20261106_185955_p32.npz")
LOCKS={
    LARGE:"3210a61aa559f43c6209bbf06fc12e6ef5ac964b8065d488431f4306dad03f58",
    SMALL[0]:"401c2c59430ef044e573300cae55d02450295fe85d8ba4579ba49fb22f9a83ee",
    SMALL[1]:"e6f052a1d6fb85d26f2b2100f73a57c85d0b9512fda9af7e550499c3fdb6522b",
}
COUNTS=4096./(2.*np.pi)
AXES=("shoulder_lift","elbow_flex","wrist_flex")


def cached(name):
    for path in (ROOT/"input"/name,CACHE/name):
        if path.is_file():
            b=path.read_bytes()
            if sha256(b).hexdigest()!=LOCKS[name]:
                raise ValueError("actuator recording changed")
            return io.BytesIO(b)
    raise FileNotFoundError("missing external recording "+name)


def steps():
    records=json.load(cached(LARGE))["step_responses"]
    for k in AXES:
        r=records[k]
        assert len(r)==120
        q=np.array([s["q_all_meas"][1:4] for s in r])*COUNTS
        ref=np.array([s["q_all_cmd"][1:4] for s in r])*COUNTS
        # Each immediate read follows its write. Infer one nominal 50 Hz
        # interval from that read. The next step has no pre-reaction sample.
        t=np.arange(len(r))*.020
        yield t,t[:-1],q-q[0],ref[:-1]-ref[0]


def smaller(file):
    with np.load(cached(file),allow_pickle=False) as z:
        for name in AXES:
            t,q,sent,u=(z[name+"/"+k] for k in ("t_dense","q_dense","t_sent","q_cmd"))
            k=np.searchsorted(t,sent[1:])-1
            assert (k>=0).all() and (np.diff(k)>0).all()
            # Last sample preceding each *next* issue. Do not sample ahead
            # of the time being predicted or use interpolated encoder labels.
            q=q[k,1:4]*COUNTS
            u=u[1:-1,1:4]*COUNTS
            yield t[k],sent[1:-1],q-q[0],u-u[0]


def table(paths):
    for j in range(24):
        p=Path(f"artifacts/cl1790_fresh_effort/original-{j}.json.gz")
        paths.add(p)
        for episode in json.load(gzip.open(p))["game"]["points"]:
            a=episode["obs"]
            if len(a)<2:
                continue
            t=np.arange(len(a))/60.
            q,ref=np.transpose(np.array([[r[2][1:4],r[3][1:4]]for r in a]),(1,0,2))*COUNTS
            # The controller emitted this reference over the intervening
            # substeps. Treat its middle as the effective send time.
            yield t,t[:-1]+.5/60.,q-q[0],ref[1:]-ref[0]


def target():
    tapes,_,_,pins,_=desk.desk.inputs()
    source=subprocess.check_output(["git","show",desk.desk.SOURCE])
    assert sha256(source).hexdigest()==pins[desk.desk.SOURCE]
    rows=list(csv.DictReader(io.StringIO(source.decode())))
    for j,tape in enumerate(tapes):
        rec=[r for r in rows if int(r["id"])==41+j]
        t=np.array([float(r["read_ms"]) for r in rec])*.001
        dt=[sum(float(r[s+"_ms"])for s in ("sense","choose","convert","ack")) for r in rec[:-1]]
        sent=t[:-1]+np.asarray(dt)*.001
        assert (sent<=t[:-1]+.0333334).all() and (sent<=t[1:]).all()
        yield t,sent,tape.q,tape.u.cumsum(0)


def features(data,auto):
    # Training-time records only. Use actual component timestamps.
    t,sent,q,u=data
    check=law.Memory(np.zeros((3,law.WIDTH)),mode="fixed",autoregressive=auto)
    check.begin(q[0],np.zeros(3),t[0])
    for r,when,v,time in zip(u,sent,q[1:],t[1:],strict=True):
        check.forecast(r,when,time)
        yield check.measure(v,time)


def fit(data,auto=True):
    points=[]
    for tape in data:
        points.extend(features(tape,auto))
    x,y=(np.array(a) for a in zip(*points,strict=True))
    gram=np.einsum("nji,njk->jik",x,x)
    cross=np.einsum("nji,nj->ji",x,y)
    weight=np.linalg.solve(gram+64.*np.eye(law.WIDTH),cross[...,None])[...,0]
    return weight,len(x)
