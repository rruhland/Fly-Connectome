"""Measure rehearsal fidelity on an unchanged stroke after two more observations."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt880_adaptive_envelope as B
from .tt4_transfer_trial import _read,_write,_hash

A,D,L,F = B.A,B.D,B.L,B.L.U.E.F
ROOT = Path('artifacts/tt881_late_fidelity')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (B,A,D,L,F,L.U.E,L.U.E.D.T.fast)]
    files += [Path(__file__),B.PLAN,B.ROOT/'summary.json',A.PLAN,F.CPP]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT880 original movement only, all 133 decisions. Keep the '
        'existing command and closed-loop gain. Sync nominal model with two '
        'additional public optical and encoder readings. Score remaining '
        'eight commands at +12, holding final reference thereafter. For '
        'diagnosis only, conservatively keep original verdict if already '
        'at contact by that step or no inbound view. No new actions or '
        'future information in a policy. Original errors inspected.',
        gate='For a delayed teacher require at most five false rejects of '
        'native successes and no more missed native faults than at +10. '
        'Must correct at least four errors where contact remains at least '
        'two controls away. Otherwise stop.'))


def run():
    for f in (PLAN,A.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    p,src = _read(A.PLAN),_read(D.PLAN)
    rows = []
    start = process_time()
    m = D.X.M.Motor()
    assert F.FEEDBACK.count('t < 10')==1
    with patch.object(F,'FEEDBACK',F.FEEDBACK.replace('t < 10','t < 8')):
        delayed = F.compiled.__wrapped__()
    F.compiled()
    L.U.init()
    prev = None
    for r in _read(B.ROOT/'summary.json')['rows']:
        i,j,k = r['i'],r['j'],r['k']
        if i!=prev:
            g = _read(Path(p['files'][p['n']+i]))
            g = g['physical'] or _read(Path(src['groups'][i//8][D.INDICES[i%8]]))
            prev = i
        pt = g['points'][j]
        w = pt['windows'][k]
        e = pt['credit'][k]['eligibility']
        assert A.predict(m,w,e)[1]==r['margins']
        a,b = w['ticks'][9:11]
        x,body = b['x'],(b['q'],a['q'],b['ref'])
        d,_ = m.readout(D.J.C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])
        h = w['pre']+w['ticks'][:13]
        original = L.grade((h[:25],d[None]))[0][0]
        assert original==r['grades'][0]
        contact = next((v['step']-w['t'] for v in pt['events'] if v['kind']=='contact'
                        and v['side']==1 and v['step']>=w['t']),None)
        late = None
        if ((contact is None or contact>12) and len(h)==27 and
            all(v['x'] is not None and v['x'][4]<-.85 for v in h[-2:])):
            d2 = np.vstack([d[2:],np.zeros((2,5))])
            with patch.object(F,'compiled',lambda:delayed):
                late = L.grade((h[2:],d2[None]))[0][0]
        rows.append(dict(i=i,j=j,k=k,contact=contact,paid=r['paid'],old=original,new=late))
    paid = np.array([r['paid'] for r in rows])
    ok = np.array([[r['old'][1],(r['new'] or r['old'])[1]] for r in rows],bool)
    rejects = (~ok&paid[:,None]).sum(0).tolist()
    misses = (ok&~paid[:,None]).sum(0).tolist()
    early = np.array([r['contact'] is not None and r['contact']>=14 for r in rows])
    useful = int(np.sum((ok[:,0]!=paid)&(ok[:,1]==paid)&early))
    stats = dict(n=len(rows),eligible=sum(r['new'] is not None for r in rows),
        rejects=rejects,misses=misses,useful=useful,
        advance=rejects[1]<=5 and misses[1]<=misses[0] and useful>=4)
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=stats,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
