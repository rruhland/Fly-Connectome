"""CL346. Recover all frozen offers including the replacement feed from CL341."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import os
import numpy as np
from . import long_attribution as study
from .long_attribution import game,digest,_read,_write

ROOT = Path('artifacts/cl346_local_effects')


def points(slot,files):
    path = study.ROOT/'frozen'/f'live-{slot//2}.json.gz'
    files.add(path)
    d = _read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    assert d['role']=='frozen' and d['panel']==slot//2
    for i,g in enumerate(d['games']):
        if i%2!=slot%2:
            continue
        requests = iter(g['requests'])
        offset = 0
        for p in g['points']:
            save = {}
            for j in range(p['offers']):
                r = next(requests)
                t = r['tick']-offset
                assert 0<t<len(p['actions']) and t not in save
                save[t] = (j,r)
            if save:
                yield i,p,save
            offset += len(p['obs'])
        assert next(requests,None) is None


def capture(slot):
    sys.setrecursionlimit(6000)
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1432_long_cut as long
    start = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    stand = game.cap.opening.live.base.stand
    files = {Path(__file__),ROOT/'PROTOCOL.md',plan}
    files.update(Path(j.__file__) for j in (study,game,w,w.W,w.G.S.C.speed,far,long,long.P.cache,
                                            long.P.V,stand,game.cap.opening))
    rows = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        m = long.P.T.motor('prior')
        orig = a.exchange
        def tap(*args,**kwargs):
            nonlocal t,last
            if t in save:
                j,r = save[t]
                ref = a.data.ctrl[a._arm_ids[1][2]].copy()
                params = (np.zeros_like(m.actor.gain),a.joints.copy(),last,ref,m.limits[0])
                cut = long.P.cache._Cut.capture(a,params)
                _,_,q,reference = p['obs'][t]
                np.testing.assert_array_equal(a.joints[:5],q)
                np.testing.assert_allclose(ref[:5],reference,atol=1.e-10,rtol=0.)
                rows.append(dict(index=[i,j,t],state=cut.state,received=cut.received,q=a.joints.copy(),
                        prev=last,ref=ref,latch=long.P.V.table_contact(p['events'],t)))
            last = a.joints.copy()
            t += 1
            return orig(*args,**kwargs)
        with patch.object(a,'exchange',tap):
            for i,p,save in points(slot,files):
                t,last = 0,None
                w.replay(a,p,p['opening_count'])
                print(slot,i,len(rows),flush=True)
    path = ROOT/f'cuts-{slot}.npz'
    np.savez_compressed(path,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(path)
    _write(path.with_suffix('.json'),dict(cpu=process_time()-start,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


def cases(slot,files):
    path = ROOT/f'cuts-{slot}.npz'
    src = path.with_suffix('.json')
    files.update((path,src))
    assert all(digest(k)==v for k,v in _read(src)['pins'].items())
    with np.load(path) as z:
        cuts = {tuple(key):{k:d for k,d in zip(z.files,row,strict=True)}
                for key,row in zip(z['index'],zip(*[z[k] for k in z.files],strict=True),strict=True)}
    for i,p,save in points(slot,files):
        for t,(j,r) in save.items():
            _,x,q,ref = p['obs'][t]
            yield cuts.pop((i,j,t)),p,t,j,r,dict(x=x,q=q,ref=ref)
    assert not cuts


if __name__=='__main__':
    capture(int(sys.argv[1]))
