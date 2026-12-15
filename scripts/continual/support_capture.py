"""CL065. Capture CL064 original stand states for paired support interventions."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import live_stand as live, live_wing as wng

ROOT = Path('artifacts/cl065_support')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'cuts.npz'


def run():
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt1432_long_cut as long
    from scripts.experimental.tt4_transfer_trial import _read,_write,_hash
    source = (wng.ROOT/'original/direct')/'fixed.json'
    files = _read(source)['files']
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    with (live.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        m = long.P.T.motor('prior')
        orig = a.exchange
        records = []
        def tap(*args,**kwargs):
            nonlocal t
            if t in onsets:
                k,window = onsets[t]
                params = long.D.args(window,m,0)
                cut = long.P.cache._Cut.capture(a,params)
                np.testing.assert_allclose(a.joints,cut.args[1],atol=1e-10)
                np.testing.assert_allclose(a.data.ctrl[a._arm_ids[1][2]],cut.args[3],atol=1e-10)
                tape = np.asarray(p['actions'][t:t+32])[:,:5]
                records.append(dict(index=[i,j,k],state=cut.state,received=cut.received,
                              latch=long.P.V.table_contact(p['events'],t),
                              commands=np.pad(tape,((0,32-len(tape)),(0,0)))))
            t += 1
            return orig(*args,**kwargs)
        with patch.object(a,'exchange',tap):
            for i,h in enumerate(files):
                f = (wng.ROOT/'original/direct')/f'fixed-{i:02}.json.gz'
                assert _hash(f)==h
                g = _read(f)
                count = 0
                for j,p in enumerate(g['points']):
                    t = 0
                    onsets = {v['t']:(k,v) for k,v in enumerate(p['windows']) if k}
                    rec = w.replay(a,p,count)
                    count = rec['count']['closing']
                assert count==g['returns']
                print(i,len(records),round(process_time()-start,2),flush=True)
        assert len(records)==20
        np.savez_compressed(DATA,limits=m.limits,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    inputs = [PLAN,source,DATA,Path(wng.__file__),Path(__file__),Path(live.__file__),Path(long.D.__file__),Path(w.__file__)]
    _write(ROOT/'cuts.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in inputs},
                                cpu=process_time()-start))


if __name__=='__main__':
    run()
