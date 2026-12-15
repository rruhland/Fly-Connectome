"""CL215. Let native contacts select from low wrist strokes, including edges."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from scipy.stats import qmc
from . import stand_screen as screen, impact_contrast as impact
from .encoder_trials import advance,stand,cap,LEAD,digest,_write,_read
from .repeat_contact import trial

ROOT = Path('artifacts/cl215_low_edge')


def design():
    return qmc.Sobol(8,seed=215).random_base2(8)*2.-1.


def motion(f,ref,lead,limits,z):
    # Estimate rear crossing from early optical velocity, allowing for a slower bounce.
    x,_,dt,vx,vy,_ = f
    for _ in range(3):
        back = np.sqrt(max(.12**2,.42**2-x*x))
        delay = (back-.094)/max(.85,-vy*.88)
        x = f[0]+vx*delay
    pan = -np.arctan2(x,back)
    clock = lead+60*(dt+delay)
    stride,lo,hi = limits[:,:5]
    target = np.empty((len(z),5))
    target[:,0] = pan+.21*z[:,0]
    target[:,1:3] = lo[1:3]+.04*(1.+z[:,1:3])**2
    target[:,3] = .59+.39*z[:,3]-.06*(z[:,1]+z[:,2])
    target[:,4] = -.737-.55*pan+1.06*z[:,4]
    rate = np.zeros_like(target)
    rate[:,[0,3,4]] = .060*z[:,5:]
    r = np.broadcast_to(ref,target.shape).copy()
    tape = np.zeros((len(z),LEAD+32,5))
    for t in range(lead+32):
        goal = np.clip(target+rate*np.clip(t+3-clock,-5.,3.),lo,hi)
        u = np.clip((goal-r)/stride,-.8,.8)
        tape[:,LEAD-lead+t] = u
        r = np.clip(r+stride*u,lo,hi)
    return tape


def roster(files):
    src = screen.ROOT/'results.json'
    s = _read(src)
    assert all(digest(f)==h for f,h in s['pins'].items())
    files.add(src)
    rows = [r for r in s['rows'] if r['sector']=='forward_low' and r['index'] is not None]
    assert len(rows)==14 and sum(r['possible'] for r in rows)==2
    return [r['index'] for r in rows]


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    d,b,bank,files = impact.load()
    files.update([Path(__file__),ROOT/'PROTOCOL.md',Path('scripts/experimental/tt29_rally_rollout.cpp')])
    files.update(Path(o.__file__) for o in (long,t,t.A,advance,advance.a,trial,stand,cap.cap))
    ix = roster(files)
    memory = trial.cuts(d,files)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    rows = []
    z = design()
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i in ix[slot::4]:
            s = memory[i]
            args = (np.zeros_like(m.actor.gain),s['q'],s['prev'],s['ref'],m.limits[0])
            c = long.P.cache._Cut(s['state'],bool(s['received']),args)
            pad = b['start_pad'][i]
            lead = LEAD-pad
            j = LEAD-b['lead'][i]
            assert pad<=j
            ref = s['ref'][:5].copy()
            for command in bank['u'][i,0,pad:j]:
                ref = np.clip(ref+m.limits[0,:5]*command,*m.limits[1:,:5])
            np.testing.assert_allclose(ref,b['at_cue'][i,5:],rtol=0.,atol=1.e-9)
            u = motion(b['estimate'][i],ref,b['lead'][i],m.limits,z)
            u[:,:j] = bank['u'][i,0,:j]
            u = np.concatenate([bank['u'][i,:1],u])[:,pad:]
            with patch.object(advance,'LEAD',lead):
                out,pre = advance.extended(a,sim,c,bool(s['latch']),u)
                for k in ('approach','exit','legal'):
                    expected = bank[k][i,0] if k!='legal' else bank['outcome'][i,0,0]
                    np.testing.assert_array_equal(out[k][0],expected)
                legal = np.zeros((len(z),3),bool)
                legal[:,0] = out['legal'][1:]
                pick = np.flatnonzero(legal[:,0])
                if len(pick):
                    for j,dz in enumerate((-.001,.001),1):
                        cut = t.A.shifted(a,c,dz)
                        obs,_ = advance.extended(a,sim,cut,bool(s['latch']),u[1+pick])
                        legal[pick,j] = obs['legal']
            rows.append(dict(index=i,outcome=legal,approach=out['approach'][1:],
                             exit=out['exit'][1:],pre=pre[1:]))
            print(i,sum(out['approach'][1:,18]==1),len(pick),legal.all(1).sum(),flush=True)
    a.close()
    stock.close()
    data = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(data,limits=m.limits,design=z,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(data)
    _write(data.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(Path(f).resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
