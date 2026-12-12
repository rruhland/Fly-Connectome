"""Measure motor authority four controls earlier on the TT1000 unsolved cases."""
from pathlib import Path
import sys
from time import process_time
from types import SimpleNamespace

import numpy as np

from . import tt1001_exit_reflex as T, tt653_body_feedback as Body
from . import tt991_novel_transfer as H
from .tt4_transfer_trial import _read, _write, _hash

B, Y, S = T.B, T.B.Y, T.B.S
ROOT = Path('artifacts/tt1003_early_authority')
PLAN = ROOT/'protocol.json'
N = 14


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    rows,info = B.read()
    s = _read(B.ROOT/'summary.json')
    assert info['files']==s['files']
    cases = [dict(i=r['game'],j=r['j'],k=r['k']) for r in rows if not any(r['legal'])]
    assert len(cases)==7 and all(not r['paid'] for r in rows if not any(r['legal']))
    files = [Path(__file__),Path(H.__file__),Path(Body.__file__),B.PLAN,B.ROOT/'summary.json',
             *[B.path(i) for i in range(len(info['files']))]]
    p = _read(B.PLAN)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(p,cases=cases,
        method='Seven TT957 practice faults with no legal TT1000 perturbation. '
        'Expand the same five local contact effects to a fourteen-drive movement '
        'beginning four controls earlier. Compare equal positive and negative '
        'probes with (1) actual original feedback drive and ten-tick contact '
        'estimate for teacher diagnosis, (2) an early estimate and the whole '
        'remaining drive already read at +6. All perturbations are computed '
        'before teacher scores. First condition has hindsight. Both are '
        'capacity tests with multiple tries. No transfer or game claims.',
        gate='Require unchanged failures on all teacher anchors and >=3/7 '
        'with an early solution under the +6-only program before considering '
        'a four-control expansion. Do not retune on these cases.'))


def impulse(m):
    with np.load(B.V.P.RESPONSE) as f:
        a,b = Body.dynamics(f['w'])
    b = b*m.limits[0][:5]
    result = [np.zeros((15,N*5))]
    for j in range(N):
        h = (a-b@m.actor.gain)@result[-1]
        h[:,5*j:5*j+5] += b
        result.append(h)
    op = np.stack(result)[:,:5]
    np.testing.assert_allclose(op[4:,:,20:],m.impulse,atol=1e-12)
    return op[4:]


def basis(m, op, x, path):
    # Use the final ten controls for optical interception as in TT1000.
    # Extra columns of op allow the displacement to start four ticks sooner.
    poses = m.mapper.predict(path)
    z = B.K.strike(np.asarray(x)[None],poses[None])[0]
    t = 60*z[0]
    j = min(10,max(1,int(np.ceil(t))))
    s = t-j+1
    def jac(i):
        e = .001*np.eye(5)
        p = m.mapper.predict(np.vstack([path[i]+e,path[i]-e]))
        block = (p[:5]-p[5:]).T@op[i]/.002
        block[3:] *= np.sign(poses[i,4])
        return block
    a,b = jac(j-1),jac(j)
    position = (1-s)*a+s*b
    _,depart,dt = B.D.effect(z,position,60.*(b-a))
    n,off = z[5:8],z[1:4]
    rel = off-n*(off@n)
    dr = (z[14:17]-z[11:14])[:,None]*dt-position[:3]
    dn = position[3:]+z[8:11,None]*dt
    tangent = (np.eye(3)-np.outer(n,n))@(dr-(off@n)*dn)-np.outer(n,rel@dn)
    J = np.vstack([tangent[[0,2]],depart])/B.SCALE[:,None]
    penalty = np.vstack([dt/.012,dn/.16,position[:3]/.050])
    normal = J.T@J+penalty.T@penalty+.32**2*np.eye(J.shape[1])
    U = np.linalg.solve(normal,J.T)
    U /= np.maximum(1.,np.abs(U).max(0)/.45)
    return U.T.reshape(5,-1,5),z


def offers(m,op,mem,pt,k,r):
    w = pt['windows'][k]
    m.pre = w['pre']
    move = Y.Select(m,mem)
    prev = np.array(w['pre'][-1]['q'])
    for j,h in enumerate(w['ticks'][:7]):
        x,q,ref = h['x'],np.array(h['q']),np.array(h['ref'])
        assert move.step(j,x,q,prev,ref,m.limits).tolist()==pt['actions'][w['t']+j]
        if j<6:
            prev = q
    assert x is not None and not move.slow
    d = move.block if move.route and move.route['use'] else move.d[6:]
    assert d.shape==(14,5)
    s = Body.body(q,prev,ref)[None]
    stride,lo,hi = [v[:5] for v in m.limits]
    for u in d[:4]:
        z = np.clip(u-s@m.actor.gain.T,-.8,.8)
        ref0 = s[:,:5]+s[:,10:]
        s = B.K.H.step(s,np.clip(ref0+stride*z,lo,hi)-ref0,m.motor)
    predicted = B.K.anticipate(s,d[4:].reshape(1,-1),m.limits,m.actor.gain,m.motor)[0]
    forecast = np.array(x)
    forecast[:3] += forecast[3:]*(4/60.)-[0.,0.,4.905*(4/60.)**2]
    forecast[5] -= 9.81*4/60.
    U,early = basis(m,op,forecast,predicted)

    p = r['packet']
    _,_,path = m.predict(p['x'],p['q'],p['prev'],p['ref'],np.array(p['drive']))
    original,_ = basis(m,op[:,:,20:],p['x'],path)
    np.testing.assert_allclose(original,p['basis'],atol=1e-11)
    V,late = basis(m,op,p['x'],path)
    past,args = H.original(m,pt,k)
    past[4:14] = p['drive']
    past[14:] = 0.
    proposals = []
    for initial,direction in [(past[:14],V),(d,U)]:
        block = np.zeros((11,32,5))
        block[:,:14] = initial+np.einsum('ij,jkl->ikl',B.probes(None)[0],direction)
        proposals.append(block)
    return np.concatenate(proposals),args,late,early


def run():
    plan = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in plan['pins'].items())
    B.C.compiled()
    S.C.worker([0])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = Y.motor('early')
    op = impulse(m)
    files, labels, cpu = [],[],0.
    with Y.course(a):
        for c in plan['cases']:
            i,j,k = c['i'],c['j'],c['k']
            f = ROOT/f'case-{i:02}.json.gz'
            if not f.exists():
                start = process_time()
                g = _read(Path(plan['games'][i]))
                pt = g['points'][j]
                mem = Y.G.Memory('carry',g['start'])
                for prior in g['points'][:j]:
                    for award in prior['credit']:
                        mem.update(award['eligibility'],award['legal'])
                for award in pt['credit'][:k]:
                    mem.update(award['eligibility'],award['legal'])
                r, = [v for v in _read(B.path(i))['rows'] if (v['j'],v['k'])==(j,k)]
                proposals,args,late,early = offers(m,op,mem,pt,k,r)
                with S.C.NEAR.local.partner.enabled([]):
                    a.launch(pt['shot'],card=pt['card'])
                    a.partner.reset(seed=pt['card']['seed'])
                    for u in pt['actions'][:pt['windows'][k]['t']+6]:
                        end,cap,_ = B.A.O.advance(a,np.array(u))
                        assert not end and not cap
                    assert np.array_equal(a.joints,args[1])
                    env = SimpleNamespace(engine=SimpleNamespace(predict=B.C.L.F.native.Rollout(a,1)))
                    y,_,rates = B.C.teacher(env,proposals,args)
                _write(f,dict(protocol=_hash(PLAN),case=c,early=early.tolist(),late=late.tolist(),
                     drives=proposals[:,:14].tolist(),legal=y.reshape(2,11).tolist(),
                     rates=rates[:,:14].tolist(),cpu=process_time()-start))
            z = _read(f)
            assert z['protocol']==_hash(PLAN)
            files.append(_hash(f))
            labels.append(z['legal'])
            cpu += z['cpu']
            print(i,np.array(labels[-1],int),cpu,flush=True)
    y = np.array(labels)
    capacity = y.any(2).sum(0).tolist()
    ok = not y[:,0,0].any() and capacity[1]>=3
    print(capacity,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,
            references=y[:,:,0].sum(0).tolist(),capacity=capacity,advance=bool(ok)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
