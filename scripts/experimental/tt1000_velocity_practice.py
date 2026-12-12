"""Measure a five-dimensional contact response on paired TT957 training strokes."""
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch

import numpy as np

from . import tt966_pitch_transfer as V, tt803_intercept_response as D
from .tt4_transfer_trial import _read, _write, _hash

Y, A, S, C, K = V.Y, V.A, V.S, V.C, V.K
ROOT = Path('artifacts/tt1000_velocity_practice')
PLAN = ROOT / 'protocol.json'
SCALE = np.array([.027, .027, .55, .55, .55])


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__), Path(V.__file__), Path(D.__file__), Path(K.__file__),
             Path(Y.__file__), Path(C.__file__), V.P.RESPONSE, V.PLAN, C.L.F.CPP,
             V.F.ROOT / 'early.json', K.S.MODEL, K.O.MAP]
    games = []
    for i, h in enumerate(_read(files[-3])['files']):
        f = V.F.ROOT / f'early-{i:02}.json.gz'
        assert h == _hash(f)
        files.append(f)
        games.append(str(f))
    _write(PLAN, dict(games=games, pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files},
        method='Historical TT957 only. At control ten for every committed ten-step drive, '
        'use TT691 and TT395 to predict one stroke, TT750 to predict the closed-loop '
        'joint response and a local contact differential to derive five coordinated '
        'probe directions. Rehearse the original and both signs of each in TT951. '
        'The training teacher measures departure, contact geometry and legal award. '
        'Verify public prefixes and original awards. No transfer or game claims.',
        gate='For a transfer test require at least 98% reference agreement and '
        'at least six original misses with one successful changed drive.'))


def mechanics(m, x, q, prev, ref, drive):
    _, t, path = m.predict(x, q, prev, ref, drive)
    poses = m.mapper.predict(path)
    z = K.strike(np.asarray(x)[None], poses[None])[0]
    j = min(10, max(1, int(np.ceil(t))))
    s = t-j+1

    # Differentiate the fitted optical encoder map only, at the one drive's poses.
    def jac(i):
        e = .001*np.eye(5)
        p = m.mapper.predict(np.vstack([path[i]+e, path[i]-e]))
        block = (p[:5]-p[5:]).T @ m.impulse[i]/.002
        block[3:] *= np.sign(poses[i, 4])
        return block
    a, b = jac(j-1), jac(j)
    position = (1-s)*a + s*b
    rate = 60.*(b-a)
    _, depart, dt = D.effect(z, position, rate)
    n, off = z[5:8], z[1:4]
    rel = off - n*(off@n)
    dr = (z[14:17]-z[11:14])[:, None]*dt - position[:3]
    dn = position[3:] + z[8:11, None]*dt
    tangent = (np.eye(3) - np.outer(n,n)) @ (dr - (off@n)*dn) - np.outer(n, rel@dn)
    # Probe lateral and vertical displacement in the face and all three exit speeds.
    J = np.vstack([tangent[[0,2]], depart])/SCALE[:,None]
    penalty = np.vstack([dt/.012, dn/.16, position[:3]/.050])
    normal = J.T@J + penalty.T@penalty + .32**2*np.eye(50)
    U = np.linalg.solve(normal, J.T)
    U /= np.maximum(1., np.abs(U).max(0)/.45)
    return z, rel, J@U, U.T.reshape(5,10,5)


def gesture(m, move, x, q, prev, ref):
    if x is None or x[4] >= -.85 or move.slow or (move.choice or {}).get('early'):
        return None
    drive = move.block if move.route and move.route['use'] else move.d[10:]
    if drive.shape != (10,5):
        return None
    z, rel, effect, basis = mechanics(m, x, q, prev, ref, drive)
    return dict(x=x, q=q.tolist(), prev=prev.tolist(), ref=ref.tolist(), drive=drive.tolist(),
                z=z.tolist(), rel=rel.tolist(), effect=effect.tolist(), basis=basis.tolist())


def measure(sim, packet, coeff, m):
    # Diagnostic isolated teacher. Keep the ordinary feedback horizon exactly ten.
    n = len(coeff)
    d = np.array(packet['drive']) + np.einsum('ij,jkl->ikl', coeff, packet['basis'])
    buf = np.zeros((n,120,6))
    buf[:, :10, :5] = d
    args = np.r_[packet['q'][:5], packet['prev'][:5], packet['ref'][:5],
                 m.limits[0][:5], m.actor.gain.ravel()]
    buf.reshape(n,-1)[:,192:192+len(args)] = args
    feedback = np.zeros((n,9))
    approach = np.zeros((n,19))
    with patch.object(sim, 'trial', C.compiled()):
        _, y = sim.trajectories(buf,C.L.P.AIM,32*C.L.P.DT,feedback=feedback,approaches=approach)
    _, ok = C.C.objective(y, feedback)
    return dict(legal=ok.tolist(), approach=approach.tolist(), feedback=feedback.tolist(),
                land=np.nan_to_num(y[:,3:6]).tolist())


def assess(m, mem, sim, w, pt, c, propose):
    m.pre = w['pre']
    move = Y.Select(m,mem)
    prev = np.array(w['pre'][-1]['q'])
    if len(w['ticks']) <= 10:
        return
    for j,r in enumerate(w['ticks'][:11]):
        x,q,ref = r['x'],np.array(r['q']),np.array(r['ref'])
        u = move.step(j,x,q,prev,ref,m.limits)
        assert u.tolist() == pt['actions'][w['t']+j]
        if j < 10:
            prev = q
    packet = gesture(m,move,x,q,prev,ref)
    if packet is None:
        return
    assert np.array_equal(sim.arena.joints,q)
    coeff, note = propose(packet)
    assert np.all(coeff[0] == 0.)
    return dict(paid=c['legal'], packet=packet, coeff=coeff.tolist(), note=note,
                **measure(sim,packet,coeff,m))


def probes(_):
    return np.vstack([np.zeros(5),np.eye(5),-np.eye(5)]), None


def path(i):
    return ROOT / f'game-{i:02}.json.gz'


def collect(plan, dest, propose):
    p = _read(plan)
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    C.compiled()
    S.C.worker([0])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = Y.motor('early')
    with Y.course(a), S.C.NEAR.local.partner.enabled([]):
        for i,file in enumerate(p['games']):
            f = dest(i)
            if not f.exists():
                t0 = process_time()
                g = _read(Path(file))
                mem = Y.G.Memory('carry',g['start'])
                rows, skipped = [], []
                for j,pt in enumerate(g['points']):
                    a.launch(pt['shot'],card=pt['card'])
                    a.partner.reset(seed=pt['card']['seed'])
                    sim = C.L.F.native.Rollout(a,1)
                    t = 0
                    for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                        while t < w['t']+10:
                            end,cap,_ = A.O.advance(a,np.asarray(pt['actions'][t]))
                            assert not end and not cap
                            t += 1
                        r = assess(m,mem,sim,w,pt,c,propose)
                        if r is not None:
                            rows.append(dict(r,j=j,k=k,opening=pt['opening_count']+k==0))
                        else:
                            skipped.append([j,k,c['legal']])
                        mem.update(c['eligibility'],c['legal'])
                assert mem.state() == g['end']
                _write(f,dict(protocol=_hash(plan), rows=rows, skipped=skipped, cpu=process_time()-t0))
            z = _read(f)
            assert z['protocol']==_hash(plan)
            print(i,len(z['rows']),sum(r['paid']!=r['legal'][0] for r in z['rows']),
                  round(z['cpu'],2),flush=True)


def read(plan=PLAN, dest=path):
    files, rows, skipped, cpu = [], [], [], 0.
    for i,_ in enumerate(_read(plan)['games']):
        f = dest(i)
        z = _read(f)
        assert z['protocol']==_hash(plan)
        files.append(_hash(f))
        rows.extend(dict(r,game=i) for r in z['rows'])
        skipped.extend(z['skipped'])
        cpu += z['cpu']
    return rows, dict(protocol=_hash(plan), files=files, cpu=cpu, skipped=skipped)


def run():
    collect(PLAN,path,probes)
    rows, info = read()
    agree = sum(r['legal'][0] == r['paid'] for r in rows)
    saves = sum(not r['paid'] and any(r['legal'][1:]) for r in rows)
    print(len(rows), agree, saves, info['cpu'])
    _write(ROOT/'summary.json',dict(**info,eligible=len(rows),agree=agree,capacity=saves,
                                    advance=agree>=.98*len(rows) and saves>=6))


if __name__=='__main__':
    globals()[sys.argv[1]]()
