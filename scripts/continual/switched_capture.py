"""CL089. Recover native onset states after actual switched-tool commands."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import live_impulse as fixed,grip_switch as varied
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl089_switched_access')
PLAN = ROOT/'PROTOCOL.md'
PANEL = (fixed,varied)


def source(panel,slot,i):
    job = PANEL[panel]
    src = job.ROOT/'results.json'
    meta = _read(src)
    role = 'carry'
    if panel:
        item = meta['history']['cold'][4*i+slot]
        assert (item['case'],item['index'])==(slot,i)
        role = item['policy']
    folder = job.folder(slot,role)
    record = folder/'fixed.json'
    assert meta['pins'][str(record)]==digest(record)
    path = folder/f'fixed-{i:02}.json.gz'
    assert _read(record)['files'][i]==digest(path)
    return path


def scene(panel,slot):
    job = fixed.base.old.observer.job
    from contextlib import ExitStack
    stack = ExitStack()
    stack.enter_context(patch.object(job,'ANGLES',PANEL[panel].ANGLES))
    stack.enter_context(job.scene(slot))
    return stack


def run(panel,slot):
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt1432_long_cut as long
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    files = {PLAN,Path(__file__),PANEL[panel].ROOT/'results.json'}
    files.update(Path(o.__file__) for o in (fixed,varied,fixed.base.stand,fixed.base.old.observer.job,w,long.D,far))
    with (scene(panel,slot),fixed.base.stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        fixed.base.old.base.check(a.model,PANEL[panel].ANGLES[slot]/.06)
        m = long.P.T.motor('prior')
        orig = a.exchange
        records = []
        def tap(*args,**kwargs):
            nonlocal t
            if t in onsets:
                k,window = onsets[t]
                cut = long.P.cache._Cut.capture(a,long.D.args(window,m,0))
                np.testing.assert_allclose(a.joints,cut.args[1],atol=1.e-10)
                np.testing.assert_allclose(a.data.ctrl[a._arm_ids[1][2]],cut.args[3],atol=1.e-10)
                records.append(dict(index=[panel,slot,i,j,k],state=cut.state,received=cut.received,
                                latch=long.P.V.table_contact(p['events'],t)))
            t += 1
            return orig(*args,**kwargs)
        with patch.object(a,'exchange',tap):
            for i in range(4):
                path = source(panel,slot,i)
                files.add(path)
                g = _read(path)
                count = 0
                for j,p in enumerate(g['points']):
                    t = 0
                    onsets = {v['t']:(k,v) for k,v in enumerate(p['windows']) if k}
                    rec = w.replay(a,p,count)
                    count = rec['count']['closing']
                assert count==g['returns']
                print(panel,slot,i,len(records),round(process_time()-start,2),flush=True)
    path = ROOT/f'cuts-{panel}-{slot}.npz'
    np.savez_compressed(path,limits=m.limits,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    files.add(path)
    _write(path.with_suffix('.json'),dict(cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(*map(int,sys.argv[1:]))
