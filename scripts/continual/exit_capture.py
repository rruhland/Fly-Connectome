"""CL143. Collect onset states from both players on two new panels."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import opening, wide_games
from .opening import _read,_write,digest

ROOT = Path('artifacts/cl143_exit_signal')
PLAN = ROOT/'PROTOCOL.md'
SOURCES = tuple(wide_games.Deck(i%2).root for i in range(4))


def source(panel,slot,i):
    root = SOURCES[panel]
    path = root/wide_games.ROLES[panel//2]/f'case-{slot}'/'stock'/'direct'/f'fixed-{i:02}.json.gz'
    assert digest(path)==_read(root/'results.json')['pins'][str(path)]
    return path


def capture(slot):
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1432_long_cut as long
    start = process_time()
    files = {PLAN,Path(__file__),w.G.S.C.NEAR.source.PLAN,*(r/'results.json' for r in SOURCES)}
    stand = opening.live.base.stand
    files.update(Path(j.__file__) for j in (w,far,long,stand,long.D,opening,wide_games))
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        m = long.P.T.motor('prior')
        orig = a.exchange
        rows = []
        def tap(*args,**kwargs):
            nonlocal t
            if t in onsets:
                k,window = onsets[t]
                cut = long.P.cache._Cut.capture(a,long.D.args(window,m,0))
                np.testing.assert_allclose(a.joints,window['ticks'][0]['q'],atol=1.e-10)
                np.testing.assert_allclose(a.data.ctrl[a._arm_ids[1][2]],window['ticks'][0]['ref'],atol=1.e-10)
                rows.append(dict(index=[panel,slot,i,j,k],state=cut.state,received=cut.received,
                                 latch=long.P.V.table_contact(p['events'],t)))
            t += 1
            return orig(*args,**kwargs)
        with patch.object(a,'exchange',tap):
            for panel in range(4):
                for i in range(4):
                    src = source(panel,slot,i)
                    files.add(src)
                    g = _read(src)
                    count = 0
                    for j,p in enumerate(g['points']):
                        t = 0
                        onsets = {v['t']:(k,v) for k,v in enumerate(p['windows'])}
                        rec = w.replay(a,p,count)
                        count = rec['count']['closing']
                    assert count==g['returns']
                print(panel,slot,len(rows),round(process_time()-start,2),flush=True)
    path = ROOT/f'cuts-{slot}.npz'
    np.savez_compressed(path,limits=m.limits,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(path)
    _write(path.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    import multiprocessing as mp
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1188_switch_witness,tt2260_low_after_high,tt1432_long_cut
    todo = [i for i in range(4) if not (ROOT/f'cuts-{i}.json').exists()]
    assert len(os.listdir('/proc/self/task'))==1
    if todo:
        with mp.get_context('fork').Pool(4) as pool:
            pool.map(capture,todo)
