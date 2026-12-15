"""CL125. Exact native prefix before the first archived optical history."""
from pathlib import Path
from time import process_time
import os
import sys
from unittest.mock import patch
import numpy as np
from . import support as b,reach_audit_score as verify
from .support import _read,_write,digest

ROOT = Path('artifacts/cl125_high_window')
PLAN = ROOT/'PROTOCOL.md'
LEAD = 20


def points(files):
    files.update([b.DATA,b.ROOT/'checks.json'])
    assert all(digest(k)==v for k,v in _read(b.ROOT/'checks.json')['pins'].items())
    with np.load(b.DATA) as f:
        for i in np.flatnonzero(f['forecast'][:,1]>1.04):
            panel,n,j,k,u = f['index'][i]
            folder = b.PANELS[panel][1]
            path = folder/f'fixed-{j:02}.json.gz'
            files.update([path,folder/'fixed.json'])
            assert digest(path)==_read(folder/'fixed.json')['files'][j]
            game = _read(path)
            yield int(i),int(u),game['points'][k]


def run(slot,core):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt1432_long_cut as long,tt273_cell_opponent as cells
    from scripts.experimental import tt29_partner_fast as native
    start = process_time()
    os.sched_setaffinity(0,{core})
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    files = {PLAN,Path(__file__),w.G.S.C.NEAR.source.PLAN,cells.ATLAS,cells.ROUTES,cells.stock.ROUTE_INDEX,
             Path(native.__file__).with_suffix('.cpp')}
    files.update(Path(o.__file__) for o in (b,b.cap.live,w,far,long.D,verify,cells,cells.stock,native))
    stock = cells.stock.load_atlas()
    records = []
    proofs = []
    with (b.cap.live.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        m = long.P.T.motor('prior')
        flight = native.NativeBallFlight(a)
        orig = a.exchange
        def tap(*args,**kwargs):
            nonlocal t,last
            if t==stop:
                ref = a.data.ctrl[a._arm_ids[1][2]].copy()
                params = (np.zeros_like(m.actor.gain),a.joints.copy(),last,ref,m.limits[0])
                cut = long.P.cache._Cut.capture(a,params)
                records.append(dict(i=i,state=cut.state,received=cut.received,
                         q=a.joints.copy(),prev=last,ref=ref,latch=long.P.V.table_contact(pt['events'],t)))
            if t==window['t']:
                np.testing.assert_allclose(a.joints,window['ticks'][0]['q'],atol=1.e-10,rtol=0.)
            last = a.joints.copy()
            t += 1
            return orig(*args,**kwargs)
        with patch.object(a,'exchange',tap):
            for j,(i,k,pt) in enumerate(points(files)):
                if j%4!=slot:
                    continue
                window = pt['windows'][k]
                t,last,stop = 0,None,window['t']-LEAD
                assert 60*pt['placements']['delivered'][k]['far_contact']['time']<stop
                w.replay(a,pt,pt['opening_count'])
                proof = verify.record(cells,stock,flight,np.array([i,k]),pt,window)
                proofs.append(proof)
                print(i,proof['proof'],len(records),flush=True)
    assert len(records)==len(proofs)
    dest = ROOT/f'cuts-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,proofs=proofs,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


def batch(fn,stem):
    import multiprocessing as mp
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1188_switch_witness,tt2260_low_after_high,tt2362_face_access,tt2310_rapid_practice
    assert len(os.listdir('/proc/self/task'))==1
    jobs = [(k,c) for k,c in enumerate(sorted(os.sched_getaffinity(0))[:4]) if not (ROOT/f'{stem}-{k}.json').exists()]
    if jobs:
        with mp.get_context('fork').Pool(4,maxtasksperchild=1) as pool:
            pool.starmap(fn,jobs,chunksize=1)


if __name__=='__main__':
    batch(run,'cuts')
