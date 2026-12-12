"""How much face access is lost by asking for a conventional drive?"""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2030_face_access as G
from .tt4_transfer_trial import _read,_hash,_write

ROOT = Path('artifacts/tt2031_lob_geometry')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'poses.npz'
TIMES = [.53,.85,1.15,1.40]


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(G.__file__),G.PLAN,G.ROOT/'summary.json',G.DATA]
    _write(PLAN,dict(pins=G.W.T.G.B.A.pins(paths),times=TIMES,
        method='On the same 87 arrivals change requested impulse only. Compare '
        'a half-second central drive to longer central lobs under approximate '
        'drag. Include the same fixed launch on all cases. For faster scans '
        'share the first pose bank. Static contact, teacher only. Test whether '
        'a single alternative recovers at least five of the 15 gaps within '
        '65 mm, eight degrees and reference slew, beyond original coverage.'))


def outgoing(x,sec):
    if sec==TIMES[0]:
        return ([0.,.7,.78]-x)/sec+[0.,.35,2.60]
    return ([0.,.7,.78]-x)/sec+[0.,.36,4.905*sec*(1+.07*sec)]


def run(slot):
    slot = int(slot)
    sec = TIMES[slot]
    arm = G.W.V.R.Arm()
    with np.load(G.LIMITS) as d:
        limits = d['limits']
    bank = G.sample(arm,limits)
    src = _read(G.M.ROOT/'summary.json')['rows']
    arr = []
    with patch.object(G,'aim',lambda x,v:G.unit(outgoing(x,sec)-v)):
        for v,(r,p,w,sep) in zip(src,G.records(),strict=True):
            meta,d = G.fit(arm,limits,bank,w['ticks'][0],sep,sep['time']-w['t']/60)
            arr.append(dict(count=meta['slew'],**d))
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,**{k:np.stack([r[k] for r in arr]) for k in arr[0]})
    _write(f.with_suffix('.json'),dict(data=_hash(f),plan=_hash(PLAN)))


def load():
    a = []
    for i in range(len(TIMES)):
        f = ROOT/f'part-{i}.npz'
        s = _read(f.with_suffix('.json'))
        assert s['data']==_hash(f) and s['plan']==_hash(PLAN)
        with np.load(f) as d:
            a.append(dict(d))
    return {k:np.stack([v[k] for v in a],axis=1) for k in a[0]}


def report():
    src = _read(G.M.ROOT/'summary.json')['rows']
    d = load()
    with np.load(G.DATA) as ref:
        for k in ref.files:
            np.testing.assert_array_equal(d[k][:,0],ref[k])
    possible = d['count'][:,:,1]>0
    results = {}
    for name,test in [('all',lambda r:True),('gap',lambda r:not r['outcomes'][-1]),
          ('low',lambda r:r['projected'][1]<1.),('deep',lambda r:r['v']['depth']>=1.1)]:
        y = possible[[test(r) for r in src]]
        results[name] = dict(n=len(y),counts=y.sum(0).tolist(),union=int(y.any(1).sum()))
    v = results['gap']['counts']
    paths = [PLAN]+[ROOT/f'part-{i}.{k}' for k in ('npz','json') for i in range(4)]
    return dict(stats=results,passed=max(v)>=v[0]+5,pins=G.W.T.G.B.A.pins(paths))


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        print(s['stats'])
        _write(ROOT/'summary.json',s)
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
