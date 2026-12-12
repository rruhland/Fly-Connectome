"""Comparable early decisions for the low left block, including earlier wins."""
from contextlib import nullcontext
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import tt1303_left_windows as L
from .tt4_transfer_trial import _hash,_read,_write

P = L.replay
ROOT = Path('artifacts/tt1385_low_starts')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'start.npz'


def left(x):
    return x is not None and x[4]<-4.25 and x[0]+x[3]*(-1.53-x[1])/x[4]<-.20


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (L,P,P.cache,P.V,P.T,P.E)]
    files.append(Path(__file__))
    groups = []
    for src in (L,P):
        files.extend([src.PLAN,src.ROOT/'summary.json'])
        for i,r in enumerate(_read(src.ROOT/'summary.json')['rows']):
            if not left(r['onset']):
                continue
            group = ('train' if i<7 else 'held') if src==L else 'transfer'
            groups.append(dict(r,group=group))
            files.append(Path(r['f']))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        groups=groups,method='All fast left projected arrivals by onset, TT1303 and TT1280. '
        'No exclusion for height or spin. Build native training cuts at control zero. '
        'First seven TT1303 train, other launches reserved. Include prior wins.'))


def run(slot):
    start = process_time()
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = P.T.motor('prior')
    sim = P.cache._env(a).engine.predict
    cuts,rows = [],[]
    for i,r in enumerate(p['groups']):
        pt = _read(Path(r['f']))['points'][r['j']]
        w = pt['windows'][r['k']]
        k = r['panel']
        partner = L.audit.pilot.S if k==1301 else P.PANELS[k].S if k!=1255 else P.F.N.S
        with (P.T.course(a),partner.enabled(a),P.S.C.NEAR.local.partner.enabled([]),
              P.F.guard.enabled(a) if k==1255 else nullcontext()):
            end = L.prefix(a,pt,r['k'],0)
            q,prev,ref = map(np.array,(w['ticks'][0]['q'],w['pre'][-1]['q'],w['ticks'][0]['ref']))
            args = (np.zeros_like(m.actor.gain),q,prev,ref,m.limits[0])
            c = P.cache._Cut.capture(a,args)
            latch = P.V.table_contact(pt['events'],end)
            d = np.zeros((1,32,5))
            tape = np.array(pt['actions'][end:end+32])
            d[0,:len(tape)] = tape[:,:5]
            with P.V.referee(latch):
                obs = P.E.measure(sim,args,d)
            assert obs['legal'][0]==r['paid']
            cuts.append(c)
            rows.append(dict(r,latch=latch,q=q.tolist(),prev=prev.tolist(),ref=ref.tolist()))
            print(i,r['launch'],r['paid'],round(process_time()-start,1),flush=True)
    P.V.X._npz(DATA,state=[c.state for c in cuts],received=[c.received for c in cuts])
    _write(ROOT/'summary.json',dict(rows=rows,protocol=_hash(PLAN),data=_hash(DATA),cpu=process_time()-start))


def load(m):
    s = _read(ROOT/'summary.json')
    assert s['protocol']==_hash(PLAN) and s['data']==_hash(DATA)
    with np.load(DATA) as f:
        for r,st,flag in zip(s['rows'],f['state'],f['received'],strict=True):
            args = (np.zeros_like(m.actor.gain),*[np.array(r[k]) for k in ('q','prev','ref')],m.limits[0])
            yield r,P.cache._Cut(st,flag,args)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
