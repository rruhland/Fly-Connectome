"""CL1939. Which directional transients can an archive identify?"""
import json
from pathlib import Path

import numpy as np

from . import desk_transfer_score as desk
from .opening_replay import LEVER

ROOT = Path("artifacts/cl1939_directional_response")
BASE = Path("artifacts/cl696_desk_response/results.json")
RESULT = ROOT/"results.json.gz"
TICK = 360./4096.


def basis(du):
    # At the encoder read, transitions are 4% into the next nominal knot.
    n = len(du)
    t = np.arange(n)
    index = t[:,None]-t[None,:]
    x = np.maximum(0.,1.-np.abs(np.minimum(index-.96,8.)[:,:,None]-np.arange(9)))
    x[index<0] = 0.
    x[index==0,0] = .04
    return np.einsum("ijk,ja->iak",x,du)


def signed(du):
    positive = np.maximum(du,0.)
    opening = positive*(np.cumsum(du<0,axis=0)==0)
    return np.stack([du-positive,positive-opening,opening])


def model(w,mode="signed"):
    negative,positive = w
    if mode=="signed":
        early = positive
    elif mode=="delay":
        early = np.column_stack((np.zeros(3),positive[:,:7],positive[:,-1]))
    elif mode=="lead":
        early = (positive+positive[:,np.minimum(np.arange(9)+1,8)])/2.
    else:
        raise ValueError(mode)
    return np.stack((negative,positive,early))


def predict(du,curve):
    return sum(np.einsum("ijk,jk->ij",basis(z),w) for z,w in zip(signed(du),curve,strict=True))


def fit(tapes,prior,split):
    # Tie the last knot in either direction. Settled holds depend on position alone.
    x = np.concatenate([np.stack((basis(np.minimum(t.u,0.)),basis(np.maximum(t.u,0.))),axis=2)
                        for t in tapes])
    y = np.concatenate([t.q[1:] for t in tapes])
    res = y-np.einsum("iajk,ak->ia",x,prior)
    if not split:
        x = x.sum(2,keepdims=True)
    result = np.stack([prior.copy()]*2)
    for j in range(3):
        a = x[:,j,:,:8].reshape(len(y),-1)
        delta = np.linalg.solve(64*np.eye(a.shape[1])+a.T@a,a.T@res[:,j])
        result[:,j,:8] += delta.reshape(-1,8)
    return result


def errors(truth,pred):
    diff = np.concatenate([a[1:]-b for a,b in zip(truth,pred,strict=True)])
    v = np.stack([np.diff(a[:6],axis=0)-np.diff(b[:5],prepend=np.zeros((1,3)),axis=0)
                  for a,b in zip(truth,pred,strict=True)])
    sign = [np.sign(a[3,0]-a[2,0])==np.sign(b[2,0]-b[1,0]) for a,b in zip(truth,pred,strict=True)]
    return dict(position=np.abs(diff).mean(0),velocity=np.abs(v).mean((0,1)),
                shoulder=sum(sign),vertical=np.abs(diff@LEVER*TICK).mean(),
                early_vertical=np.abs(v@LEVER*TICK).mean())


def archive():
    tapes,_,_,pins,clock = desk.inputs()
    base = np.array(json.loads(BASE.read_bytes())["gain"])
    predictions = {k:[] for k in ("zero","prior","pool","signed","pool_update","signed_update")}
    for j,t in enumerate(tapes):
        assert not signed(t.u)[2].any()
        if j<10:
            continue
        predictions["zero"].append(np.zeros_like(t.u))
        predictions["prior"].append(predict(t.u,np.stack([base]*3)))
        for name in tuple(predictions)[2:]:
            w = fit(tapes[:j if name.endswith("update") else 10],base,name.startswith("signed"))
            predictions[name].append(predict(t.u,model(w)))
    stats = {k:errors([t.q for t in tapes[10:]],v) for k,v in predictions.items()}
    pooled = fit(tapes,base,False)
    w = fit(tapes,base,True)
    variants = dict(pool=model(pooled),**{k:model(w,k) for k in ("signed","delay","lead")})
    for t in tapes:
        for k in ("delay","lead"):
            np.testing.assert_array_equal(predict(t.u,variants[k]),predict(t.u,variants["signed"]))
    return dict(clock=clock,predictions=predictions,stats=stats,pins=pins),variants
