"""Return to the wrist table, then try a new drop with and without prior adaptation."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2381_timing_audit as V, tt2257_wrist_cross_audit as X
from .tt4_transfer_trial import _hash,_read,_write

T,A,G = V.T,V.A,X.G
E,P = T.E,X.A.P
ROOT = Path('artifacts/tt2382_wrist_revisit')
PLAN = ROOT/'protocol.json'
ROLES = ('carry','reset')
JOBS = [(2382121301+i,k,j) for i,((_,k),j) in enumerate(zip(T.JOBS,[2,3,4,6],strict=True))]


def design():
    ROOT.mkdir()
    p = _read(T.PLAN)
    files = [Path(__file__),Path(V.__file__),Path(X.__file__),V.ROOT/'summary.json',
             T.PLAN,X.SUMMARY,X.cross.PLAN,X.cross.FIT,X.S.PLAN,Path(G.panel.__file__),
             Path(G.rig.__file__),Path(P.__file__),Path(X.S.__file__)]
    files.extend(X.path(j) for _,_,j in JOBS)
    p['pins'].update(_read(V.ROOT/'summary.json')['pins'])
    p['pins'].update(_read(X.cross.PLAN)['pins'])
    p['pins'].update(T.L.W.pins(files))
    _write(PLAN,dict(p,jobs=JOBS,roles=ROLES,
        method='Four independent pairs. Reconstruct the TT2380 table-timed first '
        'drop updates from public observations with the TT2256 pregame table '
        'memory resident. Revisit every previously successful TT2256 wrist-only '
        'historical game live once. On a new seed in the same unknown drop '
        'conditions compare carrying just the prior bounce state across the '
        'table game vs resetting it. No physics or profile index in either '
        'controller. Explicit task switch and separate memories. No updates '
        'between pairs. All hardware and command checks still required.',
        gate='Require exact table replay including images by digest, actions, '
        'legal events and memory. Credit faster adaptation if first-rise MAE '
        'and mean absolute error over the first five qualified rises each '
        'fall by at least 20 percent without losing any 30-flight run or cap. '
        'No credit for accuracy if any drop fails the first five. Report all '
        'first rises, counts and endings.'))


def actor(nominal,limits,previous=None):
    m = T.actor(nominal,limits,'table')
    if previous is not None:
        b = m.bounce
        b.g,b.e,b.trials = previous['g'],previous['e'],previous['trials']
        b.bias = np.array(previous['bias'])
        assert b.state()==previous
    return m


def path(k,role):
    return ROOT/f'{k}-{role}.json.gz'


def run(slot):
    i = int(slot)
    seed,k,j = JOBS[i]
    A.check(_read(PLAN))
    nominal,_ = A.cameras()
    deck = X.S.checked()
    table = P.player()
    table.restore(X.S.start(j))
    first = _read(T.path(k,'table'))
    learner = actor(nominal,np.array(first['limits']))
    V.verify(first,learner,T.JOBS[i][0],k,_read(T.PLAN))
    state = learner.bounce.state()
    assert table.checkpoint()==X.S.start(j)
    with (E.J.G.longer_neck(),patch.object(E.B.board,'drawing',E.H.B.drawing),
          E.B.env(i) as (venue,hw),patch.object(E.D,'PROFILES',T.PROFILES)):
        assert hw==first['hardware']
        a,pair,wide,rig,_,limits = venue
        env = (a,pair,wide,rig,E.H.initial(rig.wrist),limits)
        np.testing.assert_allclose(limits,first['limits'],rtol=0,atol=1e-15)
        ref = _read(X.path(j))
        assert G.rig.hardware(a)==ref['hardware']
        assert P.target.baseline.survey(env[4])==_read(P.target.ROOT/'survey.json')
        a.max_steps = 1000000
        with patch.object(G.panel.phase.L,'WristOnly',G.TRACKERS['retained']):
            game = G.panel.play(env,X.cross.FIT,table,table.checkpoint(),deck,
                                'retained',j,None,float('inf'))
        # Native event tuples round-trip through JSON as arrays.
        assert G.panel.digest_json(game)==G.panel.digest_json({f:ref[f] for f in game})
        assert state==learner.bounce.state() and table.checkpoint()==game['end']
        _write(path(k,'game'),dict(protocol=_hash(PLAN),key=k,state=state,
              digest=G.panel.digest_json(game),source=_hash(X.path(j)),returns=game['returns']))
        print(k,'retained',game['returns'],flush=True)
        with E.B.board.builder(E.B.SPEC):
            guard = E.J.audit.drops.audit_cad()
            w = E.D.make_world(k,view='wrist')
            try:
                E.A.X.U.configure(w,venue)
                for role in ROLES:
                    m = actor(nominal,w.limits,state if role=='carry' else None)
                    before = m.bounce.state()
                    t,rgb = E.A.drop(w,m,seed,T.L.CAP)
                    proof = E.D.check_drop(t,guard)
                    rise = T.F.D.H.replay(w,t)
                    assert table.checkpoint()==game['end']
                    _write(path(k,role),dict(role=role,protocol=_hash(PLAN),hardware=hw,
                        trial=t,rgb=rgb,history=m.history,limits=np.asarray(w.limits).tolist(),
                        before=before,final=m.bounce.state(),delay=m.bounce.delay,proof=proof,
                        rise=rise,table=G.panel.digest_json(table.checkpoint())))
                    print(k,role,T.F.B.count(t),t['score'],t['reason'],t['ticks'],flush=True)
            finally:
                w.close()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
