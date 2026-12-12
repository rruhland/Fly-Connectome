"""Prospective paired test of the early direct correction on rapidly changing shots."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt1243_early_game as C, tt1205_blocked_feed as score, tt1220_clamp_guard as guard
from .tt4_transfer_trial import _read,_write,_hash

N,T,G = C.N,C.T,C.G
A = N.L.A
ROOT = Path('artifacts/tt1255_early_transfer')
PLAN = ROOT/'protocol.json'
ROLES = ('prior','center')
COUNT = 12


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists() and _read(C.ROOT/'summary.json')['first']['paid']==[False,True]
    with patch.multiple(A,ROOT=ROOT,SEED=12551212,N=COUNT):
        deck,count,sources = A.allocate()
    _write(ROOT/'sources.json.gz',sources)
    p = _read(score.T.PLAN)
    for f in (N.PLAN,score.T.PLAN,T.PLAN):
        assert not set(deck['fingerprints'].values()).intersection(_read(f)['deck']['fingerprints'].values())
    end = score.path(11)
    assert _hash(end)==_read(score.ROOT/'summary.json')['records'][-1]['digest']
    files = [Path(__file__),Path(C.__file__),Path(guard.__file__),Path(score.__file__),
             C.PLAN,C.ROOT/'summary.json',C.WEIGHTS,score.PLAN,score.ROOT/'summary.json',
             score.T.PLAN,end,ROOT/'sources.json.gz']
    p['pins'].update(C.check()['pins'])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(deck=deck,start=_read(end)['end'],allocator_files=count,pins=p['pins'],
        roles=ROLES,indices=list(range(COUNT)),method='TT1180 and clamp guard, new openings, '
        'continue from corrected TT1205 memory, independent online carry. Center uses '
        'unchanged TT1243 direct policy. Matched first changed awards. Require independent '
        'physics replay of the center branch and every changed control game. Log '
        'any simultaneous blocked reply and stop for review.',
        gate='Historical gate was missed. This small prospective falsification checks '
        'whether threshold activates on novel flights and preserves wins. Require at '
        'least two net matched saves, zero losses, no additional immediate failure '
        'and no lower median to pursue a larger experiment. No qualification claim.'))


@contextmanager
def course(a):
    with N.course(a),guard.enabled(a):
        yield


def run(role,slot):
    raw = G.P.summarize
    def summarize(points,grid):
        c = raw(points,grid)
        del c['by_request']
        return c
    s = _read(C.WEIGHTS)
    log = []
    policy = C.policy(np.array(s['weights']['all']),s['threshold'],C.early.P.model.Arm(),log)
    if role=='prior':
        policy = G.H.Slow
    @contextmanager
    def context(a):
        with course(a),patch.object(G.H.U.R.G,'Slow',policy):
            yield
    def check(g):
        N.S.check_game(g)
        assert not any(map(score.blocked,g['points']))
    with (patch.multiple(G,ROOT=ROOT,PLAN=PLAN,ROLES=ROLES,INDICES=list(range(COUNT)),
                         motor=lambda _:T.motor('prior'),Memory=T.Memory,context=context,check_families=check),
          patch.object(G.P,'summarize',summarize)):
        G.run(role,int(slot))
    _write(ROOT/f'{role}-checks.json',dict(protocol=_hash(PLAN),checks=log))


def read(role):
    ref = _read(ROOT/f'{role}.json')
    games = []
    state = _read(PLAN)['start']
    for i,h in enumerate(ref['files']):
        f = ROOT/f'{role}-{i:02}.json.gz'
        assert _hash(f)==h
        g = _read(f)
        assert g['protocol']==_hash(PLAN) and g['start']==state and g['complete']
        state = g['end']
        games.append(g)
    assert len(games)==COUNT
    return games,dict(digest=_hash(ROOT/f'{role}.json'),stats=ref['stats'],
        changes=N.L.metrics.summarize(N.L.metrics.records(games)),reply=ref['coverage']['reply_rate'])


def report():
    old,before = read('prior')
    new,after = read('center')
    changed,points = [],[]
    ready = _read(G.S.C.NEAR.source.PLAN)['ready']
    with (G.S.C.speed.fast_court(),C.audit.W.court(ready) as (a,_),course(a),
          G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        for i,(left,right) in enumerate(zip(old,new,strict=True)):
            assert N.opening(left)==N.opening(right)
            first = T.first(i,(left,right))
            if first is not None:
                changed.append(first)
            else:
                assert len(left['points'])==len(right['points'])
                assert all(x['actions']==y['actions'] and x['events']==y['events']
                           for x,y in zip(left['points'],right['points'],strict=True))
            for role,g in [('center',right)]+([('prior',left)] if first else []):
                count = 0
                for j,pt in enumerate(g['points']):
                    item = C.audit.replay(a,pt,count)
                    points.append(dict(role=role,i=i,j=j,**item))
                    count = item['count']['closing']
                assert count==g['returns']
    result = dict(protocol=_hash(PLAN),prior=before,center=after,first=changed,
                  steps=sum(p['steps'] for p in points),witness=points)
    _write(ROOT/'summary.json',result)
    print(before['stats'],after['stats'],changed,result['steps'])


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
