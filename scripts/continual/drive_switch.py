"""CL234. Change torque and command delivery at the credited cue."""
from contextlib import contextmanager
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import path_response_trials as native
from .path_response_trials import cap,stand,advance,history,motor,digest,_read,_write

ROOT = Path('artifacts/cl234_drive_switch')
BODIES = ((1.,0),(.70,0),(1.,2),(.70,2))
PROGRAMS = ((0,0),(1,0),(2,0),(3,0),(1,6),(2,6),(3,6))


def references(u,ref,limits):
    stride,lo,hi = limits[:,:5]
    x = ref[:5].copy()
    r = []
    for row in u:
        x = np.clip(x+stride*row,lo,hi)
        r.append(x)
    return np.array(r)


def pursue(u,ref,limits,lead,start):
    if not lead:
        return u.copy()
    targets = references(u,ref,limits)
    stride,lo,hi = limits[:,:5]
    x = ref[:5].copy()
    out = u.copy()
    for i in range(len(out)):
        if i>=start:
            out[i] = np.clip((targets[min(i+lead,len(out)-1)]-x)/stride,-.8,.8)
        x = np.clip(x+stride*out[i],lo,hi)
    return out


def commands(u,ref,limits):
    return np.stack([pursue(u,ref,limits,*choice) for choice in PROGRAMS])


def deliver(u,lag):
    if lag==0:
        return u.copy()
    assert 0<lag<u.shape[1]
    return np.pad(u[:,:-lag],((0,0),(lag,0),(0,0)))


@contextmanager
def scale(sim,factor):
    model,axes = sim.model,np.asarray(sim.axes)[:5]
    assert len(set(axes))==5
    fields = (model.actuator_gainprm,model.actuator_biasprm,model.actuator_forcerange)
    before = [a[axes].copy() for a in fields]
    assert np.all(before[0][:,0]>0) and np.all(before[2][:,1]>0)
    assert np.all(model.actuator_forcelimited[axes])
    try:
        for a,w in zip(fields,before):
            a[axes] = factor*w
        yield
        for a,w in zip(fields,before):
            np.testing.assert_array_equal(a[axes],factor*w)
    finally:
        for a,w in zip(fields,before):
            a[axes] = w
            np.testing.assert_array_equal(a[axes],w)


def evaluate(t,long,a,sim,body,s,lead,u,factor):
    args = (np.zeros_like(body.actor.gain),s['q'],s['prev'],s['ref'],body.limits[0])
    c = long.P.cache._Cut(s['state'],bool(s['received']),args)
    with scale(sim,factor):
        q,out = native.execute(a,sim,long,body,s,lead,u)
        # TT2160 stores teacher impact diagnostics in trace row zero. Replace it
        # with the actual initial joint reading from the public cue before saving.
        q[:,0] = s["q"][:5]
        y = np.zeros((len(u),3),bool)
        y[:,0] = out['legal']
        ids = np.flatnonzero(y[:,0])
        if len(ids):
            with patch.object(advance,'LEAD',lead):
                for k,dz in enumerate((-.001,.001),1):
                    cut = t.A.shifted(a,c,dz)
                    z,_ = advance.extended(a,sim,cut,bool(s['latch']),u[ids])
                    y[ids,k] = z['legal']
    return q[:,:13],out['approach'],y


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2160_deep_contact as view
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(o.__file__) for o in (native,history,history.trial,stand,cap.cap,t,t.A,long,advance,advance.a,view))
    test,_ = history.load(files)
    cuts = native.checked(native.PREV/f'cuts-{slot}.npz',files)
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
            u = commands(test['commands'][i,0,:lead+32],s['ref'],body.limits)
            assert abs(u).max()<=.80000001
            records = [evaluate(t,long,a,sim,body,s,lead,deliver(u,lag),factor) for factor,lag in BODIES]
            q,approach,y = map(np.stack,zip(*records))
            np.testing.assert_array_equal(approach[0,0],test['approach'][i,0])
            assert y[0,0,0]==test['outcome'][i,0,0] and y[0,0].all()==test['outcome'][i,0].all()
            assert np.all(np.isfinite(q[:,:,:7]))
            np.testing.assert_array_equal(q[:,4:,:7],np.repeat(q[:,:1,:7],3,axis=1))
            rows.append(dict(index=i,q=q,approach=approach,outcome=y,ref=s['ref'][:5],
                             u=np.pad(u,((0,0),(0,14-lead),(0,0)))))
    assert not cases
    a.close()
    stock.close()
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,limits=body.limits,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
