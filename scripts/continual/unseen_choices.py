"""CL156. Issue CL154's crossed motions at the held-out CL152 stock cuts."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import unseen_capture as source, stroke_choices as job
from .unseen_capture import ROOT,PLAN,LEAD,_read,digest
from .stroke_choices import arc,high,phase,advance,windup,stand,_write


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as F,tt1730_approach_history as opt
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    path = ROOT/f'cuts-{slot}.json'
    assert all(digest(k)==v for k,v in _read(path)['pins'].items())
    files = {PLAN,Path(__file__),path,path.with_suffix('.npz'),high.face.DATA,
             high.face.ROOT/'checks.json',body.MODEL,F.BANK}
    files.update(Path(o.__file__) for o in (source,source.cap,job,arc,high,high.face,high.face.w,high.early,
                 phase,advance,advance.a,windup,arc.tracking,stand,body,opt,long,t.A,F,F.Q.K,F.Q.T,F.W.M,F.Q.L))
    motor = high.Motor()
    with np.load(path.with_suffix('.npz')) as f,np.load(F.BANK) as b:
        s,bank = dict(f),dict(b)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    rows = []
    with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),
          patch.object(advance,'LEAD',LEAD),patch.object(windup,'LEAD',LEAD)):
        for i,k,p in source.points(files):
            if i%4!=slot:
                continue
            assert p['card']['id'] not in motor.practiced
            w = p['windows'][k]
            tick = w['ticks'][0]
            f = opt.flight(tick['x'])
            paid = p['credit'][k-1]['t']
            j = next(j for j,h in enumerate(w['pre']) if phase.eligible('credit',h['x'],paid<w['t']-LEAD+j))
            first = opt.flight(w['pre'][j]['x'])
            original = np.asarray(p['actions'][w['t']-LEAD:w['t']])[:,:5]
            d = dict(early=first,lead=LEAD-j,start_pad=0,u=original[None])
            prefix,estimate,at_cue = job.prepare(d,w,m.limits,motor,paid)
            n, = np.flatnonzero(s['i']==i)
            args = (np.zeros_like(m.actor.gain),s['q'][n],s['prev'][n],s['ref'][n],m.limits[0])
            c = long.P.cache._Cut(s['state'][n],bool(s['received'][n]),args)
            latch = bool(s['latch'][n])
            z = np.pad(prefix,((0,0),(0,32),(0,0)))
            state = windup.measure(a,sim,c,latch,z)[1]
            np.testing.assert_allclose(state[0],np.r_[tick['q'][:5],tick['ref'][:5]],rtol=0.,atol=1.e-9)
            u = job.tapes(prefix,state,m.limits,motor,F,bank,opt,w,f)
            length = min(32,len(w['ticks']))
            np.testing.assert_allclose(u[0,LEAD:LEAD+length],np.array(p['actions'][w['t']:w['t']+length])[:,:5],
                                       rtol=0.,atol=1.e-10)
            fixed = 3*int(arc.active(first))+int(arc.active(f))
            out,pre = advance.extended(a,sim,c,latch,u)
            labels = [out['legal']]
            assert bool(labels[0][0])==p['credit'][k]['legal']
            for dz in (-.001,.001):
                moved = t.A.shifted(a,c,dz)
                labels.append(advance.extended(a,sim,moved,latch,u)[0]['legal'])
            y = np.stack(labels,axis=1).astype(bool)
            rows.append(dict(index=i,group=int(i>=23),launch=p['card']['id'],leg=k,cue=first,estimate=estimate,
                   onset=f,at_cue=at_cue,state=state,u=u,start_pad=0,lead=d['lead'],fixed=fixed,
                   pre=pre,approach=out['approach'],outcome=y,landing=out['landing'],exit=out['exit']))
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()
    stock.close()


if __name__=='__main__':
    source.batch(run,'trial')
