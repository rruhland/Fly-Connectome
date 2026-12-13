"""Separate teacher information in a touch, a miss ranking, and a tie break."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2313_drill_reuse as U
from .tt4_transfer_trial import _read,_write,_hash

Q,S = U.Q,U.S
ROOT = Path('artifacts/tt2314_failure_information')
PLAN = ROOT/'protocol.json'
MODES = ['graded','touch','wins','random']
SEED = 23141213


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(U.__file__),U.PLAN,U.ROOT/'summary.json']
    _write(PLAN,dict(pins={**_read(U.PLAN)['pins'],**S.W.T.G.B.A.pins(files)},modes=MODES,seed=SEED,
        method='TT2313 graded advantage over tied failures prompted this comparison. '
        'Start with the same six complementary movements and the same innovation '
        'tapes as TT2312 and TT2313. Keep quality grades on legal strokes. On '
        'failure use full teacher grade, prefer a touch, tie all failures or '
        'break ties with independent random numbers. Recover exact graded '
        'trajectories and drill wins control. Report 20 rapid and 43 drill '
        'separately. Repeat practice diagnosis only. Native touch labels are '
        'a teacher upper bound on feedback that may be inferred visually.',
        gate='Require three extra graded solves vs tied and vs random in each '
        'group to credit failure ranking generally. Prefer contact alone if '
        'within one solve of graded and at least two above both controls on '
        'each group. No promotion or fresh qualification.'))


def replay(mode,group,i,z,noise,order,measure):
    raw = []
    def evaluate(v):
        obs = measure(v)
        random = np.random.default_rng([SEED,group,i,len(raw)]).random(6)
        raw.append(obs)
        win,cost,hit = obs.T
        alt = dict(touch=1.-hit,wins=0.,random=random,graded=cost)[mode]
        return np.stack([win,np.where(win,cost,alt)],1)
    start = Q.initial('coverage',z,order,noise[0])
    moves,result,chosen = Q.practice(start,noise,evaluate)
    return dict(moves=moves,result=result,chosen=chosen,raw=np.vstack(raw))


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    _,bank,orders = Q.load()
    a,m,sim = S.L.setup(slot)
    drills = U.sources(m)
    rapid = S.cases(m)[S.N:]
    optics = U.D.Z.E.bank()[2]
    rows = []
    with S.L.P.T.course(a),S.L.P.S.C.NEAR.local.partner.enabled([]):
        for k in range(slot,63,3):
            group = int(k>=20)
            if group:
                i = k-20
                r,p,w,c,latch = drills[i]
                t = w['ticks'][0]
                ref = t['ref']
                q,eta = S.P.K.predict(t['x'],optics)
                z = U.actions(S.W.key([t],None,0))
                noise = U.innovations(i)
            else:
                i = k+S.N
                r,c,latch,ref,q,eta,*_ = rapid[k]
                z = bank[i]
                noise = Q.innovations(i)
            cache = {}
            def measure(v):
                keys = [a0.tobytes() for a0 in v]
                missing = [j for j,key in enumerate(keys) if key not in cache]
                if missing:
                    moves = S.P.T.motion(ref,m.limits,q,eta,v[missing])
                    s = S.D.score(a,sim,c,latch,moves)
                    out = np.stack([s['legal'],S.P.T.C.F.B.cost(s),s['approach'][:,18]],1)
                    for j,b in zip(missing,out,strict=True):
                        cache[keys[j]] = b
                return np.stack([cache[key] for key in keys])
            records = [replay(mode,group,i,z,noise,orders['coverage'],measure) for mode in MODES]
            rows.append(dict(k=k,prefix=r['prefix'],**{n:np.stack([v[n] for v in records])
                                                      for n in records[0]}))
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(f.with_suffix('.json'),dict(data=_hash(f),plan=_hash(PLAN)))


def report():
    parts,drill,files = [],[],[Path(__file__),PLAN,Q.DATA]
    for j in range(3):
        f = ROOT/f'part-{j}.npz'
        files.extend([f,f.with_suffix('.json'),U.ROOT/f'part-{j}.npz'])
        assert _read(f.with_suffix('.json'))==dict(data=_hash(f),plan=_hash(PLAN))
        with np.load(f) as g,np.load(files[-1]) as v:
            parts.append(dict(g))
            drill.append(dict(v))
    def assemble(parts,key):
        ix = np.argsort(np.concatenate([d[key] for d in parts]))
        return {k:np.concatenate([d[k] for d in parts])[ix] for k in parts[0]}
    d,g = assemble(parts,'k'),assemble(drill,'i')
    np.testing.assert_array_equal(d['k'],np.arange(63))
    np.testing.assert_array_equal(d['prefix'][20:],g['prefix'])
    np.testing.assert_array_equal(d['prefix'][:20],Q.J.check('carry')['prefix'][S.N:])
    with np.load(Q.DATA) as rapid:
        np.testing.assert_allclose(d['moves'][:20,0],rapid['actions'][::4],atol=1.e-11)
        np.testing.assert_allclose(d['result'][:20,0],rapid['results'][::4],atol=1.e-10)
    for k,j in [(0,0),(2,4)]:
        np.testing.assert_allclose(d['moves'][20:,k],g['moves'][:,j],atol=1.e-11)
        np.testing.assert_allclose(d['result'][20:,k],g['out'][:,j],atol=1.e-10)
    _,bank,orders = Q.load()
    for k in range(63):
        group = int(k>=20)
        i = k-20 if group else k+S.N
        noise = U.innovations(i) if group else Q.innovations(i)
        z = U.actions(g['key'][i]) if group else bank[i]
        for j,mode in enumerate(MODES):
            stream = iter(d['raw'][k,j].reshape(4,6,3))
            rec = replay(mode,group,i,z,noise,orders['coverage'],lambda _:next(stream))
            for n,b in rec.items():
                np.testing.assert_allclose(b,d[n][k,j],atol=1.e-11)
    win = d['result'][:,:,:,0].astype(bool)
    assert (win[:,:,:6]==win[:,:1,:6]).all()
    out = {}
    for a,b in [('rapid',win[:20]),('drill',win[20:])]:
        out[a] = {}
        for j,mode in enumerate(MODES):
            paid = b[:,j].any(1)
            base = b[:,0].any(1)
            out[a][mode] = dict(curve=[int(b[:,j,:k].any(1).sum()) for k in (6,12,18,24)],
                saved_by_grades=int((base&~paid).sum()),lost_by_grades=int((paid&~base).sum()))
    scores = np.array([[h[k]['curve'][-1] for k in MODES] for h in out.values()])
    ref = scores[:,2:].max(1)
    return dict(pins=S.W.T.G.B.A.pins(files),groups=out,
        grades=bool(np.all(scores[:,0]>=ref+3)),
        touch=bool(np.all((scores[:,1]>=scores[:,0]-1)&(scores[:,1]>=ref+2))))


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['groups'],s['grades'],s['touch'])
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
