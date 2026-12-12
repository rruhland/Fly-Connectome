"""Audit single-input errors and resolution dependence of table contact."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2218_bounce_phase as E
from .tt4_transfer_trial import _read,_write,_hash

B,H,W = E.B,E.H,E.W
ROOT = Path('artifacts/tt2219_precision_audit')


def quant(x):
    return np.percentile(x,[10,50,90]).tolist()


def report():
    paths = [Path(__file__),H.DATA]
    for m in (B,E):
        r = m.ROOT/'record.json'
        rec = _read(r)
        assert rec['plan']==_hash(m.PLAN) and rec['data']==_hash(m.DATA)
        paths.extend([m.PLAN,m.DATA,r])
    with np.load(B.DATA) as f,np.load(E.DATA) as g,np.load(H.DATA) as prior:
        v,y,x,s = (f[k] for k in ['v','y','x','s'])
        assert len(set(f['prefix']))==len(v)==61
        np.testing.assert_array_equal(prior['labels'][:,:6],y[:49])
        np.testing.assert_array_equal(prior['packets'][:,:3],x[:49])
        u = g['v']
    assert np.isfinite(v).all() and np.isfinite(u).all()
    np.testing.assert_allclose(v[:,0],y,rtol=0,atol=1.e-9)
    np.testing.assert_allclose(u[0,:,0],v[:,0],rtol=0,atol=1.e-10)
    e = (v[:,:,:3]-y[:,None,:3])*[1000,1000,65]
    original = {k:np.median(abs(e[:,i]),axis=0).tolist() for i,k in enumerate(B.ROLES)}
    shifted = abs(e[:,len(B.ROLES):,1]).reshape(len(y),len(B.MM),3,2)
    sensitivity = {str(mm):dict(mm=quant(shifted[:,k,2]),above=(shifted[:,k]>2.).sum((0,2)).tolist())
                   for k,mm in enumerate(B.MM)}
    rates = {}
    end = len(E.PHASE)-1
    for scale,w in zip(E.MULT,u,strict=True):
        diff = w[:,0]-w[:,end]
        diff[:,2] -= 60/(480*scale)
        np.testing.assert_allclose(diff,0.,rtol=0,atol=1.e-9)
        z = w[:,:,1]*1000
        rates[str(scale*480)] = dict(spread=quant(np.ptp(z[:,:end+1],axis=1)),
            shift=quant(abs(z[:,end+1:]-z[:,:1])),bias=quant(z[:,0]-1000*y[:,1]))
    np.testing.assert_allclose(sensitivity['1.0']['mm'],rates['480']['shift'],atol=1.e-9)
    one = rates['480']['spread'][1]
    return dict(pins=W.T.G.B.A.pins(paths),original=original,sensitivity=sensitivity,rates=rates,
        optical_error=np.median(abs(x[:,0]-s[:,:6]),axis=0).tolist(),
        sensitive=sensitivity['1.0']['above'][2]*4>=2*len(v),
        phase=one>5. and rates['3840']['spread'][1]<=.25*one)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['optical_error'],s['rates'],s['phase'])
