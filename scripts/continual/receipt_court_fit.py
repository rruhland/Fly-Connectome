"""CL2019. Fit with past movements only, then check previously seen later readings."""
import gzip
import json
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np

from . import body_mirror_score as log, receipt_court as sim, field_drops as drops

ROOT = Path("artifacts/cl2019_receipt_court")
PLAN = ROOT/"PROTOCOL.md"
FIT = ROOT/"motions.json.gz"
CHOICES = {"same":0., "early":-1., "late":1.}


def pins(files):
    root = Path.cwd()
    return {str(p.resolve().relative_to(root)):sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(files))}


def store(path,record):
    raw = json.dumps(record,separators=(",",":"),allow_nan=False).encode()
    with path.open("xb") as fp:
        fp.write(gzip.compress(raw,mtime=0))


def read(path):
    r = json.loads(gzip.decompress(path.read_bytes()))
    assert pins(map(Path,r["pins"]))==r["pins"]
    return r


def axes(d):
    return np.pad(d,((0,0),(1,1)))


def chronological(model,tape):
    t,sent,q,u = tape
    # Issuance and read times for a replay, using only reference levels.
    episode = sim.motion.Response(model,sim.motion.ZERO,t[0])
    out = []
    for at,ref,end in zip(sent,u,t[1:],strict=True):
        episode.acknowledge(ref,at)
        out.append(episode.predict(end))
        episode.feedback((0.,0.,0.),end,learn=False)
    return np.array(out)


def translated(tape):
    t,sent,q,u = tape
    x = np.arange(len(q))/30.
    return x,x[:-1]+.0075,q,u


def diagnostics():
    start = process_time()
    files = {Path(__file__),PLAN,log.REPORT,Path(log.desk.__file__),log.desk.BASE,
             Path(log.desk.desk.__file__),Path(drops.__file__),drops.OLD,drops.CURVES}
    desk = log.desk
    old = desk.archive()[0]
    tapes = list(log.source.target())
    assert len(tapes)==18
    fixed = sim.bank(files)
    arm = sim.bank(files)
    for tape in tapes[:10]:
        sim.complete(arm,tape)
    kernels = {k:sim.kernel(arm,x) for k,x in CHOICES.items()}
    kernels["table"] = sim.kernel(fixed)
    pred = {k:[] for k in (*kernels,"receipt")}
    nominal = drops.models()[0][0].copy()
    nominal[106] = 0.
    for tape in tapes:
        t,sent,q,u = tape
        step = np.diff(u,axis=0,prepend=0.)
        assert not desk.signed(step)[2].any()
        body = sim.Court(np.tile(nominal,(len(kernels),1)),np.stack(list(kernels.values())))
        all_cmd = np.tile(axes(u),(len(kernels),1,1))
        yh = body.advance(all_cmd)[:,:,2:5]
        np.testing.assert_array_equal(yh[:3],np.repeat(yh[:1],3,axis=0))
        for k,y in zip(kernels,yh,strict=True):
            pred[k].append(y)
        pred["receipt"].append(chronological(arm,tape))
        np.testing.assert_allclose(yh[0],chronological(arm,translated(tape)),atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(yh[3],chronological(fixed,translated(tape)),atol=1.e-10,rtol=0.)
    # Prefer a fitted signed curve, not one that used any of the final eight.
    preds = {k:v[10:] for k,v in pred.items()}
    for k in ("prior","signed"):
        preds[k] = old["predictions"][k]
    stats = {}
    for k,y in preds.items():
        errors = desk.errors([a[2] for a in tapes[10:]],y)
        stats[k] = {a:np.asarray(b).tolist() for a,b in errors.items()}
        stats[k]["mae"] = float(np.mean(errors["position"]))
        print(k,stats[k]["mae"],stats[k]["shoulder"],flush=True)
    source = log.desk.desk.SOURCE
    ref = json.loads(log.REPORT.read_bytes())["pins"][source]
    assert ref==old["pins"][source]
    data = dict(kernels={k:v.tolist() for k,v in kernels.items()}, predicted={k:[y.tolist() for y in v]
             for k,v in preds.items()},stats=stats,public={source:ref},pins=pins(files),
             fitted=arm.n,cpu=process_time()-start)
    store(FIT,data)


if __name__=="__main__":
    diagnostics()
