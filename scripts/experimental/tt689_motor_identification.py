"""Learn nonlinear, motor-local increment response from paid and failed physical attempts."""
import sys
from time import process_time
from pathlib import Path

import numpy as np

from . import tt653_body_feedback as B
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path("artifacts/tt689_motor_identification")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"response.npz"
SCALE = np.repeat([1.,.035,.12,.06],5)
N = 48
SEED = 689
ROLES = ("linear","dense","motor")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    B.check()
    files = [Path(__file__),Path(B.__file__),B.PLAN,B.MODEL]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Use exactly the 47 TT653 training and 16 evaluation releases. Fit absolute next "
               "joint increment to current angle, last increment, reference lag and reference change "
               "per tick. Linear ridge vs fixed tanh features fully mixing the state vs the same "
               "number of nonlinear features confined to the increment, lag and command of a single "
               "motor. All outputs see all features. Fit by accumulating second moments, no gradient "
               "training. Use every distinct suffix before visible exit including failures. Predict "
               "both arms of 192 paired interventions open loop given their starting states and "
               "next five signed reference changes. Score differential final angle and differential "
               "last movement in addition to absolute errors. Same overlapping windows as TT653.",
        gate="Advance the local fit only if paired five-tick angle RMS is at least 30 percent lower "
             "than TT653 and linear, at least 15 percent lower than dense and the final increment "
             "RMS is at least 20 percent lower than TT653. If passed test control on altered "
             "preparations. These observations are a historical system identification exercise."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return B.check()


def traces(p):
    train,held = [],[]
    ids = _read(B.INDEX)["rows"]
    for i in p["use"]:
        samples = []
        for j in range(13):
            r = _read(B.source(i,j))
            prev = r["cut"]["prev"]
            seq = []
            for z in r["public_suffix"][:22]:
                if z["x"] is None or z["x"][4]>=-.85:
                    break
                seq.append(B.body(z["q"],prev,z["ref"]))
                prev = z["q"]
            samples.append(np.asarray(seq))
        if ids[i]["parent"] in p["held"]:
            for a in samples[1:]:
                n = min(len(a),len(samples[0]))
                if n>=6:
                    held.append(np.stack([samples[0][:n],a[:n]]))
        else:
            train.extend(s for s in samples if len(s)>1)
    return train,held


def reference(s):
    return np.diff(s[...,:5]+s[...,10:15],axis=-2)


def layers(role):
    rng = np.random.default_rng(SEED)
    a = np.zeros((20,N*5))
    if role=="motor":
        for i in range(5):
            a[np.array([5,10,15])+i,i*N:(i+1)*N] = rng.normal(size=(3,N))/np.sqrt(3.)
    elif role=="dense":
        a[:] = rng.normal(size=a.shape)/np.sqrt(20.)
    elif role=="linear":
        return a[:,:0],np.empty(0)
    else:
        raise ValueError(role)
    strength = np.geomspace(.4,6.,N)
    a *= np.tile(strength,5)
    b = rng.normal(size=5*N)*.6
    return a,b


def encode(x,a,b):
    z = x/SCALE
    return np.column_stack([np.ones(len(x)),z,np.tanh(z@a+b)])


def learn(train,role):
    a,b = layers(role)
    x = np.vstack([np.c_[s[:-1],reference(s)] for s in train])
    y = np.vstack([s[1:,5:10] for s in train])
    h = encode(x,a,b)
    reg = np.eye(h.shape[1])*1.e-5*len(y)
    return a,b,np.linalg.solve(h.T@h+reg,h.T@y)


def step(s,u,model):
    a,b,w = model
    dy = encode(np.c_[s,u],a,b)@w
    return np.c_[s[:,:5]+dy,dy,s[:,10:]+u-dy]


def windows(held):
    # [start, arm, clock, state]
    return np.stack([s[:,t:t+6] for s in held for t in range(s.shape[1]-5)])


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def compare(held,models,w):
    seq = windows(held)
    u = reference(seq)
    y = seq[:,:,-1]
    target = y[:,1]-y[:,0]
    def errors(e):
        return dict(angle=rms(e[:,:5]),movement=rms(e[:,5:10]))
    out = {}
    a,b = B.dynamics(w)
    d = seq[:,1,0]-seq[:,0,0]
    for i in range(5):
        d = d@a.T+(u[:,1,i]-u[:,0,i])@b.T
    out["tt653"] = errors(d-target)
    for k,m in models.items():
        x = seq[:,:,0].reshape(-1,15)
        for i in range(5):
            x = step(x,u[:,:,i].reshape(-1,5),m)
        x = x.reshape(y.shape)
        out[k] = dict(errors(x[:,1]-x[:,0]-target),absolute=errors((x-y).reshape(-1,15)))
    return out


def run():
    p = check()
    start = process_time()
    train,held = traces(p)
    original = _read(B.MODEL)
    assert len(held)==original["held"]
    assert len(windows(held))==original["stats"]["samples"]
    models = {k:learn(train,k) for k in ROLES}
    scores = compare(held,models,np.array(original["w"]))
    np.testing.assert_allclose(scores["tt653"]["angle"],original["stats"]["rms"][0],rtol=1.e-10)
    m = scores["motor"]
    passed = (m["angle"]<=.7*min(scores["tt653"]["angle"],scores["linear"]["angle"])
              and m["angle"]<=.85*scores["dense"]["angle"] and m["movement"]<=.8*scores["tt653"]["movement"])
    np.savez_compressed(MODEL,**dict(zip(("a","b","w"),models["motor"],strict=True)))
    out = dict(cpu=process_time()-start,protocol=_hash(PLAN),model=_hash(MODEL),scores=scores,advance=passed,
               samples=len(windows(held)),pairs=len(held),training=sum(len(s)-1 for s in train))
    print(out)
    _write(ROOT/"summary.json",out)


if __name__=="__main__":
    if sys.argv[1]=="design":
        design()
    else:
        run()
