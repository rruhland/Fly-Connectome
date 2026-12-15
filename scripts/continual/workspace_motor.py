"""CL239. Send the CL238 candidate movements from actual historical cue states."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import mount_access_score as audit
from .mount_access import native,history,stand,drive,cap,digest,_read,_write,advance,prior

ROOT = Path('artifacts/cl239_workspace_motor')


def load(files):
    meta = audit.ROOT/'results.json'
    files.add(meta)
    info = _read(meta)
    assert info['accurate'] and info['chosen'] is None
    assert all(digest(k)==v for k,v in info['pins'].items())
    z,_ = history.load(files)
    data = native.checked(audit.ROOT/'trial-0.npz',files)
    assert not data['faults'].any()
    return z,data['targets'],audit.trial.cases(files)


def issue(rows,arm,lead,ref,limits):
    rates = np.stack([drive.T.drive(arm,r) for r in rows])
    r = rows.copy()
    r[:,0] -= lead/60
    with patch.object(prior.window,'LEAD',lead):
        return prior.window.movement(ref,limits,None,r,rates,lead)


def evaluate(t,long,a,body,sim,s,lead,u):
    q,out = native.execute(a,sim,long,body,s,lead,u)
    q[:,0] = s['q'][:5]
    y = np.zeros((len(u),3),bool)
    y[:,0] = out['legal']
    ids = np.flatnonzero(y[:,0])
    args = (np.zeros_like(body.actor.gain),s['q'],s['prev'],s['ref'],body.limits[0])
    c = long.P.cache._Cut(s['state'],bool(s['received']),args)
    if len(ids):
        with patch.object(advance,'LEAD',lead):
            for j,dz in enumerate((-.001,.001),1):
                cut = t.A.shifted(a,c,dz)
                result,_ = advance.extended(a,sim,cut,bool(s['latch']),u[ids])
                y[ids,j] = result['legal']
    return dict(q=q,outcome=y,approach=out['approach'],exit=out['exit'])


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as kine
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',kine.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(o.__file__) for o in (native,history,history.trial,stand,cap.cap,t,t.A,long,
                   drive.T,advance,advance.a,audit,audit.trial,kine,prior.window))
    z,targets,cuts = load(files)
    a,body,sim,stock,_ = audit.trial.setup(t,core,np.zeros(3))
    arm = kine.Arm()
    arm.coef[:3,0] += stand.DELTA
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i in range(slot,62,4):
            s = cuts[tuple(z['index'][i])]
            lead = z['lead'][i]
            n = lead+32
            r = targets[i].reshape(-1,23)
            ids = np.flatnonzero(np.isfinite(r[:,0]))
            u = z['commands'][i,:4,:n]
            if len(ids):
                u = np.concatenate([u,issue(r[ids],arm,lead,s['ref'],body.limits)])
            assert np.max(np.abs(u))<=.80000001
            # Only issue repeated programs once per state.
            unique,inv = np.unique(u,axis=0,return_inverse=True)
            result = evaluate(t,long,a,body,sim,s,lead,unique)
            actual = {k:x[inv.ravel()] for k,x in result.items()}
            np.testing.assert_array_equal(actual['approach'][:4],z['approach'][i,:4])
            np.testing.assert_array_equal(actual['outcome'][:4,0],z['outcome'][i,:4,0])
            np.testing.assert_array_equal(actual['outcome'][:4].all(1),z['outcome'][i,:4].all(1))
            row = dict(index=i,nominal=len(unique),perturbed=2*result['outcome'][:,0].sum())
            for k,x in actual.items():
                full = np.full((len(r),*x.shape[1:]),False if x.dtype==bool else np.nan,dtype=x.dtype)
                full[ids] = x[4:]
                row[k] = full.reshape(2,-1,*x.shape[1:])
            rows.append(row)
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
