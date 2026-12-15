"""CL145. Native stereo observations for fixed first arrivals and chosen rolls."""
import os
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import wrist_grid_score as grid
from .wrist_grid_score import job,optical,_read,_write,digest

ROOT = Path('artifacts/cl145_camera_choices')
PLAN = ROOT/'PROTOCOL.md'


def branch(a,res,ready,live,roi,game,p,window,onset,tape,reference):
    camera,rig,stride,lo,hi = res
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    sensor = roi.observer(rig,a.control_dt,False,camera)
    actor = game.Policy(None).base
    ref = np.array(ready)
    departure = []
    start = window['t']
    issued = []
    for t in range(start+110):
        q = a.joints.copy()
        _,x,*_ = sensor.step(t,camera,q)
        u = actor.command(x,q,ref,stride,lo,hi)
        j = t-start
        if j==0:
            np.testing.assert_array_equal(x,onset)
            np.testing.assert_allclose(ref,window['ticks'][0]['ref'],rtol=0.,atol=1.e-10)
        if j>=0 and x is not None and x[4]>.85:
            departure.append([t,x.tolist()])
        if j>=0 and not departure:
            u = np.r_[tape[j],0.] if j<32 else np.zeros(6)
        if t<start or (reference is not None and j<len(reference['windows'][0]['ticks'])):
            np.testing.assert_allclose(u,(reference or p)['actions'][t],atol=1.e-10,rtol=0.)
        issued.append(u.tolist())
        _,_,done,cap,_ = a.exchange(u,live.S.MP.FAR_COMMAND)
        ref = np.clip(ref+stride*u,lo,hi)
        assert not cap
        if done or sum(e['kind']=='legal_return' and e['side']==1 for e in a.events)==2:
            break
    else:
        raise RuntimeError('first award unresolved')
    hit = any(e['kind']=='contact' and e['side']==1 for e in a.events)
    paid = sum(e['kind']=='legal_return' and e['side']==1 for e in a.events)==2
    if reference is not None:
        assert departure[:5]==reference['windows'][0].get('outgoing',[])[:5],(p['card']['id'],departure[:5])
    return dict(issued=live.digest_json(issued),hit=hit,paid=paid,packets=departure[:5],ticks=len(issued))


def run(slot,core):
    import traceback
    try:
        collect(slot,core)
    except Exception:
        traceback.print_exc()
        raise


def collect(slot,core):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt571_consolidation as game,tt549_signed_onset as live,tt546_install as roi
    start = process_time()
    os.sched_setaffinity(0,{core})
    d,_,files = grid.load()
    stand = optical.new.opening.live.base.stand
    files.update([PLAN,Path(__file__),Path(grid.__file__),live.S.C.NEAR.source.PLAN])
    files.update(Path(o.__file__) for o in (stand,w,far,game,live,roi,roi.ROI,live.S.C,live.S.V))
    ready = _read(live.S.C.NEAR.source.PLAN)['ready']
    results = []
    with stand.arena_context():
        live.S.C.worker([core])
        a,res = live.S.M.WORLD[0]
        optical.new.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        with patch.object(w.N,'S',far),w.N.course(a),live.S.C.NEAR.local.partner.enabled([]):
            for i in np.flatnonzero(d['first']&(d['index'][:,2]==slot)):
                g,panel,b,n,j,k = d['index'][i]
                cap = optical.new if g else optical.old
                path = cap.source(panel,b,n)
                files.add(path)
                p = _read(path)['points'][j]
                assert not k and p['card']['id']==d['launch'][i]
                wide = None
                if g:
                    other = cap.source(panel+2,b,n)
                    files.add(other)
                    wide = _read(other)['points'][j]
                    assert wide['card']==p['card'] and wide['windows'][0]['t']==p['windows'][0]['t']
                observations = []
                for r in range(5):
                    reference = p if not r else wide if r==d['wide'][i] else None
                    v = branch(a,res,ready,live,roi,game,p,p['windows'][0],d['onset'][i],d['u'][i,r],reference)
                    assert v['hit']==(d['approach'][i,r,18]==1) and v['paid']==d['outcome'][i,0,r],(i,r,v)
                    if g and r==d['wide'][i]:
                        assert v['packets']==wide['windows'][0].get('outgoing',[])[:5]
                    observations.append(v)
                results.append(dict(index=d['index'][i].tolist(),launch=p['card']['id'],obs=observations))
                print(slot,len(results),round(process_time()-start,2),flush=True)
    _write(ROOT/f'packet-{slot}.json',dict(cpu=process_time()-start,rows=results,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(job.batch,'ROOT',ROOT):
        job.batch.batch(run,'packet')
