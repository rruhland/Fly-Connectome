"""CL232. One feedforward compensation of the retimed joint path."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import path_response_score as fit
from .path_response_score import job,skill,history,motor,digest,_write,_read
from .path_response_trials import cap,stand,advance

ROOT = Path('artifacts/cl232_path_correction')
ROLES = ('original','compensate','further','unrelated','random')


def offsets(delta,error,unrelated,direction):
    def unit(v):
        return v/max(1.e-14,np.linalg.norm(v))
    distance = min(.12,.80*np.linalg.norm(error))
    return delta+distance*np.stack([np.zeros(5),-unit(error),unit(delta),-unit(unrelated),unit(direction)])


def programs(model,paths,limits,initial,meta,others,random):
    us,changes = [],[]
    for (idx,clock,*d),other,vec in zip(meta,others,random,strict=True):
        r = paths[int(idx)]
        delta = np.array(d)
        x = skill.features(r,initial,clock,delta,limits,r['source'])['x']
        shifts = offsets(delta,model.predict(x),other,vec)
        changes.append(shifts-delta)
        us.append([motor.path.adapt(r,s,clock,initial[5:],limits) for s in shifts])
    return np.swapaxes(us,0,1),np.swapaxes(changes,0,1)


def prepare(files):
    meta = fit.ROOT/'results.json'
    files.add(meta)
    assert 'full' in _read(meta)['allowed']
    assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
    paths,limits,_ = fit.demonstrations(files)
    z,_ = fit.load(files)
    model = fit.fit(z)['full']
    assert model.n==395
    test,_ = history.load(files)
    random = np.random.default_rng(232).normal(size=(len(test['index']),4,5))
    earlier = model.predict(z['x'][z['panel']==-1]).reshape(103,4,5)
    return paths,limits,model,test,earlier,random


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(o.__file__) for o in (fit,job,skill,motor,motor.path,history,history.trial,stand,cap.cap,
                                             long,t,t.A,advance,advance.a))
    paths,limits,model,test,earlier,random = prepare(files)
    cuts = job.checked(job.PREV/f'cuts-{slot}.npz',files)
    cases = {tuple(v):{k:x[i] for k,x in cuts.items()} for i,v in enumerate(cuts['index'])}
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,body,sim,stock = stand.setup(t)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i,ix in enumerate(test['index']):
            if ix[0]%4!=slot:
                continue
            s = cases.pop(tuple(ix))
            lead = test['lead'][i]
            n = lead+32
            initial = np.r_[s['q'][:5],s['ref'][:5]]
            u,change = programs(model,paths,limits,initial,test['meta'][i],earlier[i],random[i])
            u = u[:,:,:n].copy()
            np.testing.assert_allclose(u[0],test['commands'][i,:4,:n],rtol=0.,atol=1.e-10)
            u[0] = test['commands'][i,:4,:n]
            moves = u.reshape(-1,n,5)
            assert abs(moves).max()<=.800000001
            q,out = job.execute(a,sim,long,body,s,lead,moves)
            y = np.zeros((len(moves),3),bool)
            y[:,0] = out['legal']
            np.testing.assert_array_equal(out['approach'][:4],test['approach'][i,:4])
            args = (np.zeros_like(body.actor.gain),s['q'],s['prev'],s['ref'],body.limits[0])
            c = long.P.cache._Cut(s['state'],bool(s['received']),args)
            ids = np.flatnonzero(y[:,0])
            if len(ids):
                with patch.object(advance,'LEAD',lead):
                    for k,dz in enumerate((-.001,.001),1):
                        cut = t.A.shifted(a,c,dz)
                        z,_ = advance.extended(a,sim,cut,bool(s['latch']),moves[ids])
                        y[ids,k] = z['legal']
            np.testing.assert_array_equal(y[:4,0],test['outcome'][i,:4,0])
            np.testing.assert_array_equal(y[:4].all(1),test['outcome'][i,:4].all(1))
            rows.append(dict(index=i,change=change,outcome=y.reshape(-1,4,3),q=q.reshape(-1,4,47,5),
                  hit=out['approach'][:,18].reshape(-1,4)==1,effort=np.linalg.norm(u-u[:1],axis=(2,3))))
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
