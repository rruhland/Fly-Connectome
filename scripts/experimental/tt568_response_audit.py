"""Whole-root-excluded signed command prediction from the TT568 actual physics tapes."""
import numpy as np
from unittest.mock import patch

from . import tt568_fixed_lineage as C
from .tt4_transfer_trial import _read, _write, _hash


def root_pairs(c):
    slots={k:_read(C.dest(c,k))for k in C.SIGNS};t=slots['root']['root_tick']+C.PULSE
    a,b,x,y=[],[],[],[]
    for z in slots.values():
        g=[r for r in z['examples'] if r['t']>=t];n=max(1.,np.sqrt(3.*len(g)))
        a.extend(np.asarray(r['features'])/n for r in g);b.extend(np.asarray(r['delta'])/n for r in g)
    if c['paid']:
        g=_read(C.dest(c,'stock'))['examples'];n=max(1.,np.sqrt(len(g)))
        a.extend(np.asarray(r['features'])/n for r in g);b.extend(np.zeros(5)for _ in g)
    l,r=({z['t']:z for z in slots[k]['examples'] if z['t']>=t}for k in ('plus','minus'))
    for j in sorted(l.keys()&r.keys()):
        x.append(np.asarray(l[j]['features'])-r[j]['features'])
        y.append(np.asarray(l[j]['delta'])-r[j]['delta'])
    return np.asarray(a),np.asarray(b),np.asarray(x),np.asarray(y)


def run():
    p=C.check();m=_read(C.MODEL)
    if not m['advance']:return
    data=[(c,root_pairs(c))for c,q in zip(p['fit'],m['rows'],strict=True) if q['usable']]
    rows=[]
    for c,(_,_,x,y) in data:
        a,b,X,Y=(np.concatenate([d[j]/(np.sqrt(len(d[j])) if j>=2 else 1.) for k,d in data if k['id']!=c['id']])
                 for j in range(4))
        H=a.T@a+.5*np.eye(a.shape[1]);rhs=a.T@b
        wa=np.linalg.solve(H,rhs);wp=np.linalg.solve(H+12.*X.T@X,rhs+12.*X.T@Y)
        z=[np.zeros_like(y),x@wa,x@wp];mask=np.abs(y)>=.025
        rows.append(dict(id=c['id'],width=c['width'],n=len(x),material=int(np.sum(mask)),
            rms={k:float(np.mean((v-y)**2)**.5)for k,v in zip(('zero','absolute','paired'),z,strict=True)},
            sign={k:int(np.sum(np.sign(v[mask])==np.sign(y[mask])))for k,v in zip(('zero','absolute','paired'),z,strict=True)}))
    rms={k:float(np.median([q['rms'][k]for q in rows]))for k in ('zero','absolute','paired')}
    p=dict(protocol=_hash(C.PLAN),model=_hash(C.MODEL),root_median_rms=rms,rows=rows,
           scope='Same actual plus/minus physical teacher correction difference after the three pulse '
                 'clocks, evaluated on omitted roots. No physiology or score is predicted. Observed body states '
                 'are factual paired branch inputs for this diagnosis, not states predicted before a pulse.')
    _write(C.ROOT/'signed-response-audit.json',p);print(rms,flush=True)
    if all(C.dest(c,k).exists() for c in C.check()['held'] for k in ('stock','absolute','paired')):
        # Encoding-only correction to the original report's NumPy scalar count.
        writer=C._write
        with patch.object(C,'_write',lambda path,result:writer(path,C.S.C.servo.util.normalize(result))):
            C.report()


if __name__=='__main__':
    run()
