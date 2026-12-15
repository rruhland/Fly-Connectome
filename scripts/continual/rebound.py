"""CL119. Upper bound on changing a stroke in response to the rebound."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import contact_band as earlier,reactive_coverage as capture
from .contact_band import policy,b,p,SHIFTS,_read,_write,digest

ROOT = Path('artifacts/cl119_rebound')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'native.npz'
OFFSETS = np.vstack([np.zeros(5),.06*np.eye(5),-.06*np.eye(5)])


def alternatives(tape,ref,limits,delay):
    stride,lo,hi = limits[:,:5]
    assert 0<delay<len(tape)
    intended = ref[:5]+np.cumsum(tape*stride,axis=0)
    now = np.broadcast_to(intended[delay-1],OFFSETS.shape).copy()
    options = np.tile(tape,(len(OFFSETS),1,1))
    for k in range(delay,len(tape)):
        target = np.clip(intended[k]+OFFSETS,lo,hi)
        options[:,k] = np.clip((target-now)/stride,-.8,.8)
        now += options[:,k]*stride
        assert (now>=lo-1.e-8).all() and (now<=hi+1.e-8).all()
    np.testing.assert_allclose(options[0],tape,rtol=0.,atol=1.e-10)
    options[0] = tape
    return options


def cue(ticks):
    k = next(i for i,r in enumerate(ticks) if r['x'] is not None and r['x'][5]>1.5)
    return k+2,np.array(ticks[k+2]['x'])


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long
    start = process_time()
    meta = earlier.ROOT/'checks.json'
    assert all(digest(k)==h for k,h in _read(meta)['pins'].items())
    files = {Path(o.__file__) for o in (earlier,capture,b,b.stand,p,policy,policy.w.transfer.t,long,s.A,s.D)}
    files.update([Path(__file__),PLAN,DATA,b.DATA,p.DATA,meta,earlier.DATA])
    with np.load(earlier.DATA) as f,np.load(p.DATA) as g:
        old,d = dict(f),dict(g)
    world,m,sim,stock = b.stand.setup(s)
    rows = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(world):
        for i,(key,pt,window,c,latch,_) in enumerate(b.records(m,long,files)):
            if not d['active'][i]:
                continue
            ticks = window['ticks']
            ref = ticks[0]['ref']
            command = policy.motion(ref,m.limits,d['values'][i,1:2])[0]
            delay,optical = cue(ticks)
            options = alternatives(command,ref,m.limits,delay)
            results = []
            for dz in SHIFTS:
                cut = s.A.shifted(world,c,dz) if dz else c
                results.append(capture.captured(s.D.score,world,sim,cut,latch,options,delay))
            win,state = map(np.stack,zip(*results,strict=True))
            np.testing.assert_array_equal(win[:,0],old['win'][len(rows),:,2])
            assert i==old['index'][len(rows)]
            assert np.min(old['approach'][len(rows),:,2,0])*60>delay
            rows.append(dict(index=i,panel=key[0],options=options,win=win,state=state,
                        optical=optical,delay=delay))
            print(i,delay,win.sum(),flush=True)
    assert len(rows)==18
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    world.close()
    stock.close()


if __name__=='__main__':
    run()
