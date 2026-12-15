"""CL221. Capture each earned public cue during a single replay per point."""
import os
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import high_capture as cap,far_cue as cue,credit_cue as signal,opening
from .far_cue import _read,_write,digest

ROOT = Path('artifacts/cl221_low_recall')


def games(files):
    yield from cue.entries(*cue.SOURCES[1],files)


def index(p,k):
    w = p['windows'][k]
    lead = len(w['pre'])
    assert lead==14
    j = next(j for j,r in enumerate(w['pre']) if signal.eligible(
        'credit',r['x'],p['credit'][k-1]['t']<w['t']-lead+j))
    assert j>0
    return w['t']-lead+j,w['pre'][j]


def run(slot,core):
    os.sched_setaffinity(0,{core})
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1432_long_cut as long
    start = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    stand = opening.live.base.stand
    files = {plan,ROOT/'PROTOCOL.md',Path(__file__)}
    files.update(Path(j.__file__) for j in (w,far,long,long.D,stand,opening,cue,cap,signal))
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
                k,h = save[t]
                ref = a.data.ctrl[a._arm_ids[1][2]].copy()
                params = (np.zeros_like(m.actor.gain),a.joints.copy(),last,ref,m.limits[0])
                cut = long.P.cache._Cut.capture(a,params)
                np.testing.assert_allclose(a.joints,h['q'],atol=1.e-10,rtol=0.)
                np.testing.assert_allclose(ref,h['ref'],atol=1.e-10,rtol=0.)
                rows.append(dict(index=[game,j,k],state=cut.state,received=cut.received,
                         q=a.joints.copy(),prev=last,ref=ref,latch=long.P.V.table_contact(pt['events'],t)))
            last = a.joints.copy()
            t += 1
            return orig(*args,**kwargs)
        with patch.object(a,'exchange',tap):
            for game,(_,path,g) in enumerate(games(files)):
                if game%4!=slot:
                    continue
                for j,pt in enumerate(g['points']):
                    save = {t:(k,h) for k in range(1,len(pt['windows'])) for t,h in [index(pt,k)]}
                    t,last = 0,None
                    w.replay(a,pt,pt['opening_count'])
                print(slot,game,len(rows),round(process_time()-start,1),flush=True)
    dest = ROOT/f'cuts-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap,'ROOT',ROOT):
        cap.batch(run,'cuts')
