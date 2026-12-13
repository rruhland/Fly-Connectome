"""Which wrist opening losses can be recovered from the original onset?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2259_opening_audit as Y, tt2324_feedback_audit as A
from .tt4_transfer_trial import _read,_write,_hash

X,H,Q = Y.study,A.H,A.Q
R,S = X.R,A.S
D = S.D
ROOT = Path('artifacts/tt2330_wrist_opening')
PLAN = ROOT/'protocol.json'
SEED = 23301213
ROLES = ('retained','common134')
COMMON = (0,1,7)


def source(i,role):
    return (X.audit.path if role=='retained' else X.path)(i)


def first_reply(events):
    received = False
    for e in events:
        if e['kind']=='legal_return':
            if e['side']==-1:
                received = True
            elif received:
                return e
    return None


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (X,Y,R,X.S.pilot,R.C.O,S,D,Q,D.P.cache,D.P.V,D.P.E)]
    files.extend([Path(__file__),X.PLAN,Y.SUMMARY,X.audit.SUMMARY,Q.ROOT/'summary.json',
                  S.P.F.BANK,R.C.S.C.NEAR.source.PLAN])
    files += [source(i,r) for i in range(8) for r in ROLES]
    _write(PLAN,dict(pins={**_read(X.PLAN)['pins'],**_read(Q.PLAN)['pins'],**S.W.T.G.B.A.pins(files)},
        roles=ROLES,common=COMMON,seed=SEED,method='Initial capture stopped on the serve-credit and moving clearance checks before saving any pairs. Verify hardware at setup only and count only after receiving. All eight TT2256 and TT2258 '
        'openings. Reconstruct the player from each original pregame memory, '
        'verify actual commands to the first public movement onset, including '
        'that step. Replay the original unaltered stroke under the short '
        'native referee. Keep the corrected attachment, stance, limits and '
        'camera estimates from the original condition. Compare 24 proposals '
        'from TT2312 complementary earlier rapid practice vs 24 smooth joint '
        'corrections to the recorded TT937 stroke, including the original. '
        'Record actual pre-commit states separately for the two camera roles. '
        'Full native reissue of each selected legal sequence required. '
        'Recorded later commands and teacher ranks are diagnosis only. '
        'Onset times and outcomes inspected in advance. Never pool roles.',
        gate='Pursue direct motor rescue if the same teacher solves at least '
        'two of three common losses for each role, with full arena verification. '
        'Report view-specific and already successful starts separately. '
        'Exclude 7694 from comparisons between sensors.'))


def prefix(env,i,role,p):
    a = env[0]
    stride,lo,hi = env[-1]
    player = X.S.pilot.player()
    player.restore(X.S.start(i))
    player.begin_point()
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    ref = np.array(_read(R.C.S.C.NEAR.source.PLAN)['ready'])
    for k,row in enumerate(p['trace']):
        q = a.joints.copy()
        x = row['estimates'][role]
        v = player.step(x,q,ref)
        np.testing.assert_allclose(v,p['actions'][k],atol=1.e-10)
        if player.move is not None:
            c = D.P.cache._Cut.capture(a,(np.zeros((5,15)),q,prev,ref,stride))
            return c,k,dict(x=x,q=q,ref=ref)
        end,cap,info = R.C.O.advance(a,v)
        assert not end and not cap
        for e in info['events']:
            if e['kind']=='legal_return':
                player.on_return(int(e['side']))
        ref = np.clip(ref+stride*v,lo,hi)
        prev = q
    raise AssertionError('Missing player onset')


def starts(t):
    bank = H.U.actions(S.W.key([t],None,0))
    order = _read(Q.ROOT/'summary.json')['order']['coverage']
    return bank[order]


def perturb(base,z):
    # A smooth movement change on each side of the mid-swing.
    j = np.arange(32)
    a,b = np.maximum(0.,1.-abs(j[None,:]-np.array([[4.],[12.]]))/5.)
    delta = .13*(a[None,:,None]*z[:,None,:5]+b[None,:,None]*z[:,None,5:])
    return np.clip(base[None]+delta,-.8,.8)


def lesson(i,role,p,env,sim,optics):
    a,limits = env[0],np.array(env[-1])
    c,k,t = prefix(env,i,role,p)
    latch = D.P.V.table_contact(p['events'],k)
    tape = D.tape(p,k)
    pose,eta = S.P.K.predict(t['x'],optics)
    noise = np.random.default_rng(SEED+i).normal(size=(4,6,10))
    baseline = D.score(a,sim,c,latch,tape[None])
    event = next((e for e in p['events'] if e.get('collider')=='learner_racket'),None)
    paid = first_reply(p['events']) is not None
    assert bool(baseline['legal'][0])==paid
    assert bool(baseline['approach'][0,18])==(event is not None)
    if event:
        np.testing.assert_allclose(baseline['exit'][0,2:5],event['velocity'],atol=1.e-7)
    result = dict(index=i,role=role,launch=p['card']['id'],onset=k,paid=paid,eta=eta,
                  public=t['x'],q=t['q'].tolist(),ref=t['ref'].tolist(),exit=baseline['exit'][0].tolist())
    curves = {}
    for mode in ('earlier','recorded'):
        if mode=='earlier':
            start = starts(t)
            def moves(z):
                return S.P.T.motion(t['ref'],limits,pose,eta,z)
        else:
            start = np.vstack([np.zeros(10),noise[0,:5]])
            def moves(z):
                return perturb(tape,z)
        def measure(z):
            s = D.score(a,sim,c,latch,moves(z))
            return np.stack([s['legal'],S.P.T.C.F.B.cost(s)],1)
        z,obs,ids = Q.practice(start,noise,measure)
        u = moves(z[ids[-1]:ids[-1]+1])
        s = D.score(a,sim,c,latch,u)
        assert bool(s['legal'][0])==bool(obs[:,0].any())
        shifts = [bool(D.score(a,sim,S.A.shifted(a,c,dz),latch,u)['legal'][0]) for dz in (-.001,.001)]
        result[mode] = dict(choices=ids.tolist(),paid=bool(s['legal'][0]),shifts=shifts,
                           exit=s['exit'][0].tolist(),u=u[0].tolist())
        curves[mode] = obs.tolist()
    return dict(result,curves=curves)


def path(i):
    return ROOT/f'pair-{i}.json.gz'


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(k))==h for k,h in _read(PLAN)['pins'].items())
    optics = H.U.D.Z.E.bank()[2]
    with R.setup(slot,'common134') as (env,_),R.C.S.C.NEAR.local.partner.enabled([]):
        a = env[0]
        hardware = R.hardware(a)
        sim = D.P.cache._env(a).engine.predict
        for i in range(slot,8,3):
            rows = []
            for role in ROLES:
                game = _read(source(i,role))
                assert hardware==game['hardware']
                p = game['points'][0]
                r = lesson(i,role,p,env,sim,optics)
                rows.append(r)
                print(i,role,r['onset'],r['paid'],r['earlier']['paid'],r['recorded']['paid'],flush=True)
            _write(path(i),dict(rows=rows,plan=_hash(PLAN)))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
