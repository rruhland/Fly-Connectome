"""CL128. Native alternative outcomes under a public table-half objective."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import roll_scale as action, payload as p, payload_score as audit, high_capture as cap
from .live_score import digest,_read,_write

ROOT = Path('artifacts/cl128_half_table')
PLAN = ROOT/'PROTOCOL.md'
MOVES = (0,-1,1,-2,2)


def outcome(win,landing):
    assert np.isfinite(landing[win,:2]).all()
    assert np.all(abs(landing[win,0])<.8) and np.all(landing[win,1]>0.)
    return np.where(win,np.where(landing[:,0]<0,-1,1),0)


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt2052_policy_transfer as s,tt2054_live_policy as F
    start = process_time()
    data,_ = audit.load('original')
    meta = p.base.ROOT/'cases.json'
    archive = _read(meta)
    assert all(digest(k)==v for k,v in archive['pins'].items())
    files = {PLAN,Path(__file__),meta,p.ROOT/'original.json',F.BANK,s.L.DATA}
    files.update(Path(o.__file__) for o in (p,p.stand,audit,action,cap,F,F.Q.K,F.W.M,F.Q.T,F.Q.L,s.L,s.D,t.A,t.D))
    with np.load(F.BANK) as f:
        bank = dict(f)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        arena,m,sim,stock = p.stand.setup(t)
    items = p.groups(t,s,m)
    records = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(arena):
        for i in range(slot,len(items),4):
            r,_,w,c,latch = items[i]
            assert r['prefix']==archive['rows'][i]['prefix']
            tick = {k:np.asarray(v) for k,v in w['ticks'][0].items()}
            u = action.motions(F,bank,tick,m.limits)[np.array(MOVES)+3]
            np.testing.assert_allclose(u[0],data['tape'][i],atol=1.e-12,rtol=0.)
            d = p.stand.relocate(arena,c)
            sides,landing = [],[]
            for dz in (0.,-.001,.001):
                cut = t.A.shifted(arena,d,dz) if dz else d
                obs = s.D.score(arena,sim,cut,latch,u)
                sides.append(outcome(obs['legal'].astype(bool),obs['landing']))
                landing.append(obs['landing'])
            if data['win'][i,1]:
                np.testing.assert_array_equal(np.array(sides)[1:,0]!=0,data['stress'][i,1])
            assert bool(sides[0][0])==data['win'][i,1]
            records.append(dict(index=i,launch=archive['rows'][i]['launch'],sides=sides,landing=landing))
            if len(records)%10==0:
                print(slot,len(records),flush=True)
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    arena.close()
    stock.close()


if __name__=='__main__':
    with patch.object(cap,'ROOT',ROOT):
        cap.batch(run,'trial')
