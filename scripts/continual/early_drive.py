"""CL058. Earlier forward drive from true, loaded CL048 start states. Teacher only."""
from pathlib import Path
import sys
from time import process_time

import numpy as np
from . import motion_capture as cap, redundancy as red, pass_feedback, motion_response
from .live_score import _read, _write, digest

ROOT = Path('artifacts/cl058_early_drive')
DATA = ROOT/'attempts.npz'
PLAN = ROOT/'PROTOCOL.md'


def select(pool,lo,clear):
    """Lowest cost first, subject to three distinct postures per time bin."""
    if not len(pool):
        return pool
    edges = np.linspace(pool[:,0].min(),pool[:,0].max(),5)
    bins = np.searchsorted(edges[1:-1],pool[:,0],side='right')
    used = [set() for _ in range(4)]
    keep = []
    for j in np.argsort(red.cost(pool),kind='stable'):
        group = used[bins[j]]
        cell = tuple(np.floor((pool[j,8:10]-lo[1:3])/.18))
        if len(group)==3 or cell in group or not clear(pool[j]):
            continue
        group.add(cell)
        keep.append(j)
    return pool[keep]


def run():
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt2310_rapid_practice as s, tt2362_face_access as g
    from scripts.experimental import tt1432_long_cut as long
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    checks = motion_response.ROOT/'checks.json'
    inputs = pass_feedback.ROOT/'results.json'
    for path in (checks,cap.ROOT/'cuts.json',inputs):
        assert all(digest(k)==v for k,v in _read(path)['pins'].items())
    with np.load(cap.DATA) as f:
        data = dict(f)
    rows = _read(inputs)['groups']['stand']
    a,m,sim,stock = red.setup(s)
    guard = ArmClearance(a.model)
    assert a.model.geom('cl026_support').id in sim.second
    np.testing.assert_array_equal(data['limits'],m.limits)
    l = g.L
    arm = l.S.body.Arm()
    arm.coef[:3,0] += red.DELTA
    bank = l.S.sample(arm,*m.limits[1:,:5])
    tree = l.cKDTree(bank[1])
    flight = l.B.H.native.NativeBallFlight(a)
    files = {DATA,PLAN,checks,inputs,cap.DATA,l.S.body.MODEL,Path(__file__)}
    files.update(Path(u.__file__) for u in (red,red.t,red.t.u,g,l,l.S,l.B.H.native,s.D,s.A))
    results = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for idx,((i,j,k),r) in enumerate(zip(data['index'],rows,strict=True)):
            assert (i,j,k)==(r['i'],r['j'],r['k'])
            if not r['high']:
                continue
            f = cap.rd.BASE/f'fixed-{i:02}.json.gz'
            files.add(f)
            p = _read(f)['points'][j]
            w = p['windows'][k]
            tick = w['ticks'][0]
            q = np.array(tick['q'][:5])
            latch = bool(data['latch'][idx])
            cut = long.P.cache._Cut(data['state'][idx],bool(data['received'][idx]),long.D.args(w,m,0))
            base = data['commands'][idx:idx+1]
            old = s.D.score(a,sim,cut,latch,base)
            assert bool(old['legal'][0])==r['won'] and bool(old['approach'][0,18])==r['contact']
            late = old['approach'][0,0]-1/60
            path = g.path(flight,{'leg':k},p,w)
            try:
                hits = l.positions(path,bank,tree,arm,np.r_[np.zeros(6),q][None],m.limits)
            except ValueError as exc:
                if 'need at least one array to concatenate' not in str(exc):
                    raise
                hits = np.empty((0,19))
            early = hits[hits[:,0]<=late]
            pool = red.candidates(early,q,m.limits,arm,l)
            cut.restore(a)
            def clear(row):
                return red.t.u.static(a,guard,row[7:12],row[12:15],row[15:18])[0]>=-.003
            options = select(pool,m.limits[1],clear)
            tapes = [base]
            for o in options:
                rate = red.t.drive(arm,o)
                tapes.append(red.t.motion(tick['ref'],m.limits,o[7:12],o[0]*60,rate,np.zeros((1,5))))
            tapes = np.concatenate(tapes)
            out = s.D.score(a,sim,cut,latch,tapes)
            np.testing.assert_allclose(out['approach'][0],old['approach'][0],atol=1.e-10)
            win = out['legal'].astype(bool)
            stress = np.zeros((len(win),2),bool)
            if win.any():
                for sign,dz in enumerate((-.001,.001)):
                    alt = s.A.shifted(a,cut,dz)
                    stress[win,sign] = s.D.score(a,sim,alt,latch,tapes[win])['legal']
            results.append(dict(index=np.full(len(win),idx),target=np.vstack([np.full(21,np.nan),options]),
                   moves=tapes,approach=out['approach'],departure=out['exit'],win=win,stress=stress,
                   counts=np.tile([len(hits),len(early),len(pool)],(len(win),1))))
            print(idx,len(hits),len(early),len(pool),len(options),win.astype(int),stress.all(1).sum(),flush=True)
    np.savez_compressed(DATA,**{k:np.concatenate([r[k] for r in results]) for k in results[0]})
    _write(ROOT/'checks.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files},
                                  cpu=process_time()-start))
    a.close()
    stock.close()


if __name__=='__main__':
    run()
