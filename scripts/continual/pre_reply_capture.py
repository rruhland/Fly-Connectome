"""CL274. Replay once per point for both outbound and receipt cuts."""
import os
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from .prep_time import cap,capture,digest,_read,_write

ROOT = Path('artifacts/cl274_pre_reply')


def schedule(pt,k):
    c = pt['credit'][k-1]
    early = pt['windows'][k-1]['outgoing'][4][0]
    receipt = c['t']+1
    assert c['legal'] and early<receipt<60*pt['placements']['delivered'][k]['far_contact']['time']
    return early,receipt


def run(slot,core):
    os.sched_setaffinity(0,{core})
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1432_long_cut as long
    start = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    stand = cap.opening.live.base.stand
    files = {plan,ROOT/'PROTOCOL.md',Path(__file__)}
    files.update(Path(v.__file__) for v in (w,far,long,long.D,stand,cap.opening,cap,capture))
    rows = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        m = long.P.T.motor('prior')
        orig = a.exchange
        def tap(*args,**kwargs):
            nonlocal t,last
            if t in save:
                k,b = save.pop(t)
                ref = a.data.ctrl[a._arm_ids[1][2]].copy()
                params = (np.zeros_like(m.actor.gain),a.joints.copy(),last,ref,m.limits[0])
                cut = long.P.cache._Cut.capture(a,params)
                rows.append(dict(index=[game,j,k,b],tick=t,state=cut.state,received=cut.received,
                          q=a.joints.copy(),prev=last,ref=ref,latch=long.P.V.table_contact(pt['events'],t)))
            last = a.joints.copy()
            t += 1
            return orig(*args,**kwargs)
        with patch.object(a,'exchange',tap):
            for game,(_,path,g) in enumerate(capture.games(files)):
                if game%4!=slot:
                    continue
                for j,pt in enumerate(g['points']):
                    save = {v:(k,b) for k in range(1,len(pt['windows'])) for b,v in enumerate(schedule(pt,k))}
                    if not save:
                        continue
                    t,last = 0,None
                    w.replay(a,pt,pt['opening_count'])
                    assert not save
                print(slot,game,len(rows),round(process_time()-start,1),flush=True)
    dest = ROOT/f'cuts-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'cuts')
