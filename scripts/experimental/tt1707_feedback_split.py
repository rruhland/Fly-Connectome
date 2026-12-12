"""Identify individual command contributions to the one live-only elbow save."""
from pathlib import Path
from itertools import product
import sys
import numpy as np
from . import tt1706_elbow_replay as Z
from .tt4_transfer_trial import _hash,_read,_write

L,D,P = Z.L,Z.D,Z.P
ROOT = Path('artifacts/tt1707_feedback_split')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir()
    f = Z.ROOT/'options.json'
    r, = [m for m in _read(f)['matched'] if m['live']!=m['tape']]
    assert r['launch']==7346 and r['leg']==4
    files = [Path(__file__),Path(Z.__file__),Z.PLAN,Z.DATA,L.PLAN,f,Z.ROOT/'summary.json']
    files += [L.ROOT/f'{role}-09.json.gz' for role in ('prior','fixed')]
    _write(PLAN,dict(pins={str(p.resolve().relative_to(Path.cwd())):_hash(p) for p in files},
        target=r,method='Previously selected 7346 contact 4 only. Native replay of all '
        'combinations of changes from the nominal isolated elbow pulse to the actual '
        'live finish at +12 and +13 and from +14, separately for elbow and others, '
        'also with and without +9 to +11 release commands. Grades only. Recorded '
        'post-intervention actions cannot be supplied to a deployed learner.'))


def batch(old,pulse,live):
    changed = live-pulse
    assert not changed[:6].any()
    codes = list(product((0,1),repeat=7))
    result = []
    for code in codes:
        u = pulse.copy()
        if not code[0]:
            u[:6] = old[:6]
        for k,sl in enumerate((slice(6,7),slice(7,8),slice(8,None))):
            if code[2*k+1]:
                u[sl,2] = live[sl,2]
            if code[2*k+2]:
                u[sl,[0,1,3,4]] = live[sl,[0,1,3,4]]
        result.append(u)
    np.testing.assert_array_equal(result[-1],live)
    return codes,np.array(result)


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    r,pt,w,c,latch = next(v for v in Z.load(m,6) if v[0]['launch']==7346 and v[0]['leg']==4)
    live = _read(L.ROOT/'fixed-09.json.gz')['points'][0]
    t = w['t']+6
    assert live['actions'][:t]==pt['actions'][:t]
    old = D.tape(pt,t)
    pulse = np.clip(old+Z.T.pulses(w['ticks'][0]['x'])[4],-.8,.8)
    codes,u = batch(old,pulse,D.tape(live,t))
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        z = D.score(a,sim,c,latch,np.concatenate([old[None],u]))
    y = z['legal']
    assert not y[0] and not y[65] and y[-1]
    for v,point in zip([0,-1],[pt,live]):
        vel = next(e['velocity'] for e in point['events'] if e['step']>t and e.get('collider')=='learner_racket')
        np.testing.assert_allclose(z['exit'][v,2:5],vel,rtol=0.,atol=1.e-7)
    s = dict(protocol=_hash(PLAN),codes=codes,legal=y[1:].tolist(),exit=z['exit'][:,2:5].tolist(),
        prior=old.tolist(),pulse=pulse.tolist(),live=u[-1].tolist())
    _write(ROOT/'summary.json',s)
    wins = np.array(codes)[y[1:]]
    print(len(wins),wins.sum(0),wins[wins.sum(1)==wins.sum(1).min()],np.array(s['exit'])[[0,65,-1]])


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
