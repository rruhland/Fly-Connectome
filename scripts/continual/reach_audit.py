"""CL103. Exact replay for stand-specific evidence at two public instants."""
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch
import os
import numpy as np
from . import live_blade,grip_recall,switched_capture as old
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl103_reach_audit')
PLAN = ROOT/'PROTOCOL.md'
PANEL = (live_blade,grip_recall)
LEAD = 12


def source(panel,slot,i):
    job = PANEL[panel]
    meta = _read(job.ROOT/'results.json')
    role = 'ordinary'
    if panel:
        record, = [z for z in meta['records']['warm'] if (z['slot'],z['round'])==(slot,i)]
        role = record['policy']
    folder = job.folder(slot,role)
    path = folder/f'fixed-{i:02}.json.gz'
    plan = folder/'fixed.json'
    assert digest(plan)==meta['pins'][str(plan)] and digest(path)==_read(plan)['files'][i]
    return path


def angle(panel,slot):
    return (grip_recall.ANGLES if panel else live_blade.live.ANGLES)[slot]


def scene(panel,slot):
    with patch.object(old,'PANEL',(old.fixed,grip_recall)):
        return old.scene(panel,slot)


def save(panel,slot,core):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt1432_long_cut as long
    start = process_time()
    os.sched_setaffinity(0,{core})
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    files = {PLAN,Path(__file__),PANEL[panel].ROOT/'results.json',w.G.S.C.NEAR.source.PLAN}
    files.update(Path(o.__file__) for o in (old,old.fixed,grip_recall,live_blade,
                  old.fixed.base.stand,old.fixed.base.old.observer.job,w,long.D,far))
    with (scene(panel,slot),old.fixed.base.stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        old.fixed.base.old.base.check(a.model,angle(panel,slot)/.06)
        m = long.P.T.motor('prior')
        orig = a.exchange
        records = []
        def tap(*args,**kwargs):
            nonlocal t
            if t in onsets:
                k,window,offset = onsets[t]
                cut = long.P.cache._Cut.capture(a,long.D.args(window,m,offset))
                np.testing.assert_allclose(a.joints,cut.args[1],atol=1.e-10)
                np.testing.assert_allclose(a.data.ctrl[a._arm_ids[1][2]],cut.args[3],atol=1.e-10)
                records.append(dict(index=[panel,slot,i,j,k,offset],state=cut.state,received=cut.received,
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
                    onsets = {v['t']+delta:(k,v,delta) for k,v in enumerate(p['windows']) if k for delta in (-LEAD,0)}
                    assert len(onsets)==2*max(0,len(p['windows'])-1)
                    count = w.replay(a,p,count)['count']['closing']
                assert count==g['returns']
    dest = ROOT/f'cuts-{panel}-{slot}.npz'
    np.savez_compressed(dest,limits=m.limits,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(panel,slot,len(records)//2,flush=True)


def records(panel,slot,files):
    src = ROOT/f'cuts-{panel}-{slot}.json'
    files.add(src)
    meta = _read(src)
    assert all(digest(p)==v for p,v in meta['pins'].items())
    with np.load(src.with_suffix('.npz')) as f:
        d = dict(f)
    for n in range(0,len(d['index']),2):
        a,b,i,j,k,offset = d['index'][n]
        assert (a,b,offset)==(panel,slot,-LEAD)
        np.testing.assert_array_equal(d['index'][n+1],[a,b,i,j,k,0])
        g = _read(source(a,b,i))
        p = g['points'][j]
        w = p['windows'][k]
        amount = g['impulse']['choices'][sum(len(v['windows']) for v in g['points'][:j])+k]
        yield d,n,p,w,amount


def batch(fn,folder,stem):
    import multiprocessing as mp
    assert len(os.listdir('/proc/self/task'))==1
    cores = sorted(os.sched_getaffinity(0))[:4]
    todo = [(panel,slot,cores[slot%len(cores)]) for panel in range(2) for slot in range(4)
            if not (folder/f'{stem}-{panel}-{slot}.json').exists()]
    if todo:
        with mp.get_context('fork').Pool(len(cores),maxtasksperchild=1) as pool:
            pool.starmap(fn,todo,chunksize=1)


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1188_switch_witness,tt2260_low_after_high,tt1432_long_cut
    batch(save,ROOT,'cuts')
