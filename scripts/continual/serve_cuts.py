"""CL251. Capture original and early opening states from the broad games."""
import os
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import successor_cuts as source,credit_cue as signal
from .low_capture import cap,opening,_read,_write,digest

ROOT = Path('artifacts/cl251_serve_transfer')


def entries(files):
    files.update(Path(m.__file__) for m in (source,source.capture,source.capture.cue,signal))
    for i,(panel,path,g) in enumerate(source.games(files)):
        assert panel==i//16
        p = next(p for p in g['points'] if p['windows'])
        w = p['windows'][0]
        pre = w['pre']
        j = next(k for k,h in enumerate(pre) if signal.eligible('original',h['x'],False))
        assert j>0 and pre[j-1]['x'] is not None and pre[j-1]['x'][1]>.15
        yield i,p,w,len(pre)-j


def run(slot,core):
    os.sched_setaffinity(0,{core})
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1432_long_cut as long
    start = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    stand = opening.live.base.stand
    files = {plan,ROOT/'PROTOCOL.md',Path(__file__)}
    files.update(Path(j.__file__) for j in (w,far,long,long.D,stand,opening,cap))
    rows = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        m = long.P.T.motor('prior')
        orig = a.exchange
        def tap(*args,**kwargs):
            nonlocal t,last
            if t in save:
                h = save[t]
                ref = a.data.ctrl[a._arm_ids[1][2]].copy()
                params = (np.zeros_like(m.actor.gain),a.joints.copy(),last,ref,m.limits[0])
                cut = long.P.cache._Cut.capture(a,params)
                np.testing.assert_allclose(a.joints,h['q'],atol=1.e-10,rtol=0.)
                np.testing.assert_allclose(ref,h['ref'],atol=1.e-10,rtol=0.)
                rows.append(dict(index=[i,t],state=cut.state,received=cut.received,
                      q=a.joints.copy(),prev=last,ref=ref,latch=long.P.V.table_contact(p['events'],t)))
            last = a.joints.copy()
            t += 1
            return orig(*args,**kwargs)
        with patch.object(a,'exchange',tap):
            for i,p,win,lead in entries(files):
                if i%4!=slot:
                    continue
                save = {win['t']-lead:win['pre'][-lead],win['t']:win['ticks'][0]}
                t,last = 0,None
                w.replay(a,p,p['opening_count'])
                print(slot,i,len(rows),round(process_time()-start,1),flush=True)
    assert len(rows)==16
    dest = ROOT/f'cuts-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap,'ROOT',ROOT):
        cap.batch(run,'cuts')
