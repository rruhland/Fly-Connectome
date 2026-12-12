"""Measure pre-step contact, separating face, rim, back and miss outcomes."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2160_deep_contact as C
from .tt4_transfer_trial import _read,_write

ROOT = Path('artifacts/tt2161_face_audit')


def dot(a,b):
    return (a*b).sum(-1)


def features(a,m):
    pos,vin,paddle = m[...,:3],m[...,3:6],m[...,6:9]
    n = a[...,7:10]*np.sign(a[...,8:9])
    gap = pos-a[...,4:7]
    radial = np.linalg.norm(np.cross(gap,n),axis=-1)
    height = dot(n,gap)
    speed = dot(n,paddle)
    closing = speed-dot(n,vin)
    hit = a[...,18]>0
    face = hit&(radial<=.076)&(height>0)
    rim = hit&(radial>.076)
    return dict(normal=n,speed=speed,closing=closing,radial=radial,height=height,
                face=face,rim=rim,back=hit&~rim&~face,miss=~hit)


def describe(v):
    return np.round(np.percentile(v,[10,50,90]),5).tolist() if len(v) else []


def stats(f,y,v,ids):
    def group(mask):
        return dict(legal=int((mask&y).sum()),total=int(mask.sum()),
            speed=describe(f['speed'][ids][mask]),tilt_z=describe(f['normal'][ids][mask,2]),
            radius=describe(f['radial'][ids][mask]),forward=describe(v[mask,1]))
    y,v = y[ids],v[ids]
    g = {k:group(f[k][ids]) for k in ('face','rim','back','miss')}
    g['won_face'] = group(f['face'][ids]&y)
    g['lost_face'] = group(f['face'][ids]&~y)
    g['won_rim'] = group(f['rim'][ids]&y)
    g['all'] = group(np.ones_like(y,bool))
    return g


def report():
    d = C.load()
    files = [C.PLAN,Path(__file__),C.P.ROOT/'summary.json']
    files += [C.ROOT/f'part-{j}.{ext}' for j in range(4) for ext in ('json','npz')]
    f = features(d['approach'],d['motion'])
    y = d['legal'].astype(bool)
    v = d['exit'][...,2:5]
    valid = ~f['miss']
    assert np.isfinite(d['motion'][valid]).all()
    np.testing.assert_allclose(np.linalg.norm(f['normal'][valid],axis=-1),1.,atol=1.e-10)
    assert not (f['miss']&y).any()
    # Velocity of the material point must agree with the rigid-body twist.
    offset = d['motion'][...,:3]-d['approach'][...,4:7]
    surface = np.copysign(.006,f['height'])-f['height']
    offset += f['normal']*surface[...,None]
    calc = d['motion'][...,12:15]+np.cross(d['motion'][...,9:12],offset)
    np.testing.assert_allclose(d['motion'][valid,6:9],calc[valid],atol=1.e-10)
    for i,r in enumerate(_read(C.P.ROOT/'summary.json')['rows']):
        b = r['late']
        np.testing.assert_array_equal(d['z'][i,96],b['z'])
        assert y[i,96]==b['paid'] and y[i,97:].sum()==b['stable']
        assert y[i,:96].reshape(4,24).sum(1).tolist()==[u[1] for u in b['trials']]
    groups = {}
    for k,sl in [('earlier',slice(0,31)),('fourth',slice(31,43)),('varied',slice(43,49))]:
        g = {name:stats(f,y,v,(sl,j)) for name,j in [('selected',96),('baseline',0)]}
        for name in ('face','rim','back'):
            won = (f[name]&y)[sl]
            g[name] = dict(available=int(won[:,:96].any(1).sum()),
                stable=int((won[:,96]&(won[:,97:].sum(1)>=12)).sum()))
        groups[k] = g
    return dict(pins=C.W.T.G.B.A.pins(files),groups=groups)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    for k,g in s['groups'].items():
        print(k,{n:[g[n],g['selected'][n]['legal']] for n in ('face','rim','back')})
