"""CL228. Hold a practiced response fixed while replacing its incoming arm state."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import successor_score as prior
from .successor_trials import source,motor,trial,capture,digest,_read,_write

ROOT = Path('artifacts/cl228_body_start')
ROLES = ('original','source','unrelated','medoid')


def restore(s,a,body,long):
    args = (np.zeros_like(body.actor.gain),s['q'],s['prev'],s['ref'],body.limits[0])
    c = long.P.cache._Cut(s['state'],bool(s['received']),args)
    c.restore(a)
    return c


def axes(a):
    paddle = a.model.joint('learner_paddle_free')
    q = np.r_[a._arm_ids[1][0],paddle.qposadr[0]+np.arange(7)]
    v = np.r_[a._near_dofs,paddle.dofadr[0]+np.arange(6)]
    return q,v,a._arm_ids[1][2]


def donors(a,body,long,files):
    import mujoco
    from scripts.experimental import tt29_rally_physics as phy
    files.add(Path(phy.__file__))
    d,b,m,pins = source.old.load()
    files.update(pins)
    starts = source.trial.cuts(d,files)
    q,v,c = axes(a)
    inc = a._joint_increments[c]
    nominal = a.model.actuator_forcerange[c].copy()
    assert a.model.na==0 and abs(a.model.opt.timestep-1/480)<1.e-15
    data = a.data
    out = []
    for i,s in enumerate(starts[:103]):
        restore(s,a,body,long)
        prev = s['prev']
        for u in m['u'][i,0,b['start_pad'][i]:14-b['lead'][i]]:
            prev = a.joints.copy()
            for _ in range(8):
                data.ctrl[c] = np.clip(data.ctrl[c]+inc*np.r_[u,0.],*body.limits[1:])
                rate = data.qvel[a._near_dofs]/phy.NOMINAL_NO_LOAD
                a.model.actuator_forcerange[c] = nominal*np.clip(1+rate[:,None]*[1.,-1.],0.,1.)
                mujoco.mj_step(a.model,data)
                a.model.actuator_forcerange[c] = nominal
        np.testing.assert_allclose(np.r_[a.joints[:5],data.ctrl[c][:5]],b['at_cue'][i],rtol=0.,atol=1.e-10)
        out.append(dict(qpos=data.qpos[q],qvel=data.qvel[v],warm=data.qacc_warmstart[v],
                        ref=data.ctrl[c],prev=prev,pose=b['at_cue'][i],launch=b['launch'][i],
                        side=np.sign(b['estimate'][i,0]),time=b['cue'][i,2]))
    return out


def alternatives(paths,states):
    ids = np.unique([r['index'] for r in paths])
    pose = np.stack([states[k]['pose'] for k in ids])
    median = ids[np.argmin(np.linalg.norm(pose[:,None]-pose,axis=2).sum(1))]
    result = {}
    for k in ids:
        s = states[k]
        paired = [j for j in ids if s['launch']!=states[j]['launch'] and s['side']==states[j]['side']]
        other = min(paired,key=lambda j:abs(states[j]['time']-s['time']))
        result[k] = (-1,k,other,median)
    return result


def swap(a,body,long,s,donor):
    import mujoco
    old = restore(s,a,body,long)
    data = a.data
    q,v,c = axes(a)
    ball = a.ball.copy()
    data.qpos[q] = donor['qpos']
    data.qvel[v] = donor['qvel']
    data.qacc_warmstart[v] = donor['warm']
    data.ctrl[c] = donor['ref']
    np.testing.assert_array_equal(a.ball,ball)
    args = (old.args[0],a.joints.copy(),donor['prev'],data.ctrl[c],body.limits[0])
    cut = type(old).capture(a,args)
    # Check newly combined geometry, never feed diagnostics to the response generator.
    mujoco.mj_forward(a.model,data)
    def near(g):
        b = a.model.geom_bodyid[g]
        return a.model.body(b).name.startswith('learner')
    for contact in data.contact:
        if contact.dist<0 and near(contact.geom1)!=near(contact.geom2):
            return None
    return dict(state=cut.state,received=s['received'],q=args[1],prev=args[2],ref=args[3],latch=s['latch'])


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',motor.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(k.__file__) for k in (source,source.old,source.trial,prior,prior.trial,trial,trial.stand,
                                           trial.advance,trial.advance.a,motor,motor.path,long,t,t.A,capture.cap))
    z,_ = prior.load(files)
    learner = motor.Motor()
    paths = prior.trial.bank(files,learner)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,body,sim,stock = trial.stand.setup(t)
    states = donors(a,body,long,files)
    match = alternatives(paths,states)
    with np.load(prior.ROOT/f'cuts-{slot}.npz') as f:
        cases = {tuple(ix):{k:f[k][i] for k in f.files} for i,ix in enumerate(f['index'])}
    records = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i,ix in enumerate(z['index']):
            if ix[2]<2 or ix[0]%4!=slot:
                continue
            s = cases[tuple(ix)]
            lead = z['lead'][i]
            n = 32+lead
            original = z['commands'][i,:4,:n]
            y,app,_ = trial.grade(t,long,a,sim,body,s,lead,original)
            np.testing.assert_array_equal(y,z['outcome'][i,:4])
            np.testing.assert_array_equal(app,z['approach'][i,:4])
            responses = np.broadcast_to(y,(4,4,3)).copy()
            approach = np.broadcast_to(app,(4,4,19)).copy()
            valid = np.ones((4,4),bool)
            ids = np.empty((4,4),int)
            for j,(idx,clock,*delta) in enumerate(z['meta'][i]):
                path = paths[int(idx)]
                def tape(ref):
                    return motor.path.adapt(path,np.array(delta),clock,ref[:5],body.limits)[:n]
                np.testing.assert_allclose(tape(s['ref']),original[j],rtol=0.,atol=1.e-10)
                ids[:,j] = match[path['index']]
                for role,k in enumerate(ids[1:,j],1):
                    changed = swap(a,body,long,s,states[k])
                    if changed is None:
                        valid[role,j] = False
                        continue
                    outcome,info,_ = trial.grade(t,long,a,sim,body,changed,lead,tape(changed['ref'])[None])
                    responses[role,j] = outcome[0]
                    approach[role,j] = info[0]
            records.append(dict(index=ix,launch=z['launch'][i],ids=ids,valid=valid,outcome=responses,approach=approach))
    a.close()
    stock.close()
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    with patch.object(capture.cap,'ROOT',ROOT):
        capture.cap.batch(run,'trial')
