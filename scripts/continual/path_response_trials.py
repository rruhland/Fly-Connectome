"""CL231. Collect paired motor intentions and encoder records on different incoming balls."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import successor_score as history, arrival_trials as practice
from .successor_trials import bank,motor,ROOT as PREV
from .arrival_trials import p,old,cap,trial,advance,stand,LEAD,digest,_read,_write

ROOT = Path('artifacts/cl231_path_response')


def checked(f,files):
    meta = f.with_suffix('.json')
    files.update([meta,f])
    assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
    with np.load(f) as z:
        return dict(z)


def training(b,m,model,paths,files):
    records = practice.records(b,m,files)
    for i,(f,x,_,_) in enumerate(records[:103]):
        a,h,t,vx,vy,vz = model.observer.predict(f,x)
        obs = np.array([a,p.PLANE,h]),np.array([vx,vy,vz]),t
        ids = [j for j,r in enumerate(paths) if b['launch'][r['index']]!=b['launch'][i]]
        u,meta = p.predict([paths[j] for j in ids],obs,b['at_cue'][i],model.limits,'learned')
        meta[:,0] = np.array(ids)[meta[:,0].astype(int)]
        yield i,u,meta


def execute(a,sim,long,body,s,lead,u,skip=0):
    args = (np.zeros_like(body.actor.gain),s['q'],s['prev'],s['ref'],body.limits[0])
    c = long.P.cache._Cut(s['state'],bool(s['received']),args)
    history = []
    native = sim.trajectories
    def capture(*args,**kwargs):
        out = native(*args,**kwargs)
        history.append(kwargs['traces'][:,skip:skip+47,6:11].copy())
        return out
    with patch.object(sim,'trajectories',capture),patch.object(advance,'LEAD',lead):
        out,_ = advance.extended(a,sim,c,bool(s['latch']),u)
    q, = history
    return q,out


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    d,b,m,files = old.load()
    files.update([motor.BANK,Path(__file__),ROOT/'PROTOCOL.md',Path('scripts/experimental/tt29_rally_rollout.cpp')])
    files.update(Path(j.__file__) for j in (long,t,t.A,advance,advance.a,stand,trial,practice,trial.cap,
                                          trial.test,cap.cap,motor,motor.cam,p,history,history.trial,old))
    model = motor.Motor()
    paths = bank(files,model)
    states = trial.cuts(d,files)
    tests,_ = history.load(files)
    assert not set(tests['launch'])&set(b['launch'][:103])
    cuts = checked(PREV/f'cuts-{slot}.npz',files)
    cases = {tuple(v):{k:x[i] for k,x in cuts.items()} for i,v in enumerate(cuts['index'])}
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,body,sim,stock = stand.setup(t)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i,u,meta in training(b,m,model,paths,files):
            if i%4!=slot:
                continue
            pad = b['start_pad'][i]
            j = LEAD-b['lead'][i]
            full = np.tile(m['u'][i,0],(5,1,1))
            full[1:,j:] = u[:,:46-j]
            q,out = execute(a,sim,long,body,states[i],LEAD-pad,full[:,pad:],j-pad)
            np.testing.assert_array_equal(out['approach'][0],m['approach'][i,0])
            np.testing.assert_array_equal(out['legal'][0],m['outcome'][i,0,0])
            np.testing.assert_allclose(q[1:,0],np.tile(b['at_cue'][i,:5],(4,1)),atol=1.e-9,rtol=0)
            rows.append(dict(index=i,initial=b['at_cue'][i],meta=meta,q=q[1:],won=out['legal'][1:]))
        for i,ix in enumerate(tests['index']):
            if ix[0]%4!=slot:
                continue
            s = cases.pop(tuple(ix))
            lead = tests['lead'][i]
            u = tests['commands'][i,:4,:lead+32]
            q,out = execute(a,sim,long,body,s,lead,u)
            np.testing.assert_array_equal(out['legal'],tests['outcome'][i,:4,0])
            np.testing.assert_array_equal(out['approach'],tests['approach'][i,:4])
            rows.append(dict(index=103+i,initial=np.r_[s['q'][:5],s['ref'][:5]],
                             meta=tests['meta'][i],q=q,won=out['legal']))
    assert not cases
    a.close()
    stock.close()
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
