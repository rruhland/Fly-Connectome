"""Randomized opponent continuations on both opening lifts that shortened games."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt870_opening_protection as T
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

J,M,W,U,S = T.J,T.M,T.W,T.U,T.J.S
ROOT = Path('artifacts/tt871_reply_sensitivity')
PLAN = ROOT/'protocol.json'
INDEX = [3,13]
ROLES = ('old','lift')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(T.ROOT/'summary.json')
    assert not s['advance'] and [s['scores'][i] for i in INDEX]==[2,1]
    files = [Path(m.__file__) for m in (T,T.R,U,M,J,J.T,J.G,W.A)]
    files += [Path(__file__),T.PLAN,T.ROOT/'summary.json',T.X.PLAN,T.R.ROOT/'summary.json']
    for i in INDEX:
        files += [T.source(i),T.path(i),T.R.ROOT/f'game-{i:02}.json.gz']
    seeds = np.random.default_rng(8711201).integers(1,2**30,(2,6)).tolist()
    _write(PLAN,dict(seeds=seeds,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Two TT870 lost long points. Both landed the initial shot. '
        'Hold original serve, approach and TT861 prior at that start fixed '
        'in both arms. Vary only the physical opponent draw after the first '
        'return. Six new paired seeds per game, no learning between branches. '
        'Score through four awards or point end. Audit exact first arrival, '
        'opening commands through contact and changed reply request. '
        'This is a truncated training diagnostic. No streak credit.',
        gate='A systematic short-horizon cost needs >=3 fewer trials reaching '
        'four in aggregate and losses in both groups. Otherwise classify as '
        'unresolved sensitivity, never reverse TT870 failed promotion.'))


class Finished(Exception):
    pass


def trial(i,seed,role,model):
    a = S.M.WORLD[0][0]
    g = _read(T.R.ROOT/f'game-{i:02}.json.gz')
    old = g['physical'] or _read(T.source(i))
    ref = _read(T.path(i))['physical'] if role=='lift' else old
    point = ref['points'][0]
    card = point['card']
    memory = T.Memory('carry',g['start'])
    memory.opening = role=='lift'
    def draw(card,leg):
        return W.A.DRAW(dict(card,reply_seed=seed) if leg else card,leg)
    tape,credit = [],[]
    class Player(J.G.Player):
        def command(self,*args,**kw):
            v = super().command(*args,**kw)
            tape.append(v.tolist())
            return v
        def award(self,legal):
            super().award(legal)
            credit.append(legal)
            if len(credit)==4:
                raise Finished
    with (patch.object(S.C.plan,'DRAW',draw),patch.object(S.M.C.core,'draw',draw),
          patch.object(J.T,'Player',Player)):
        try:
            p = J.T.point(card,point['shot'],0,0,model,memory)
            assert p['reason']!='timeout'
            end = p['reason']
        except Finished:
            end = 'four_awards'
    pl = a.point_placements()
    d = pl['delivered'][0]
    arrival = W.A.receipts.arrival(a.events,d)
    assert arrival==W.A.receipts.arrival(point['events'],point['placements']['delivered'][0])
    t = d['near_contact']['step']
    assert credit[0] and tape[:t]==point['actions'][:t] and len(tape)>=t
    assert list(draw(card,1))==list(pl['requested'][1]['target'])
    assert list(draw(card,1))!=list(W.A.DRAW(card,1))
    events = [o['legal'] for o in M.P.rally_outcomes(a.events) if o['reward'] is not None]
    assert events==credit
    return dict(credit=credit,paid=sum(credit),end=end,arrival=arrival,target=list(draw(card,1)),
                tape=digest_json(tape),events=digest_json(a.events),opening=digest_json(tape[:t]))


def path(i,j):
    return ROOT/f'pair-{i:02}-{j}.json'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    S.C.worker([4 if slot==0 else 3])
    S.M.WORLD[0][0].max_steps = 1000000
    model = T.Motor()
    with patch.object(M,'Memory',T.Memory),M.context():
        i = INDEX[slot]
        for j,seed in enumerate(p['seeds'][slot]):
            f = path(i,j)
            if f.exists():
                assert _read(f)['protocol']==_hash(PLAN)
                continue
            t = process_time()
            r = [trial(i,seed,k,model) for k in ROLES]
            assert r[0]['target']==r[1]['target'] and r[0]['arrival']==r[1]['arrival']
            assert r[0]['opening']!=r[1]['opening']
            _write(f,dict(i=i,j=j,seed=seed,results=r,cpu=process_time()-t,protocol=_hash(PLAN)))
            print(i,j,[z['paid'] for z in r],flush=True)


def report():
    groups = [[_read(path(i,j)) for j in range(6)] for i in INDEX]
    assert all(r['protocol']==_hash(PLAN) for group in groups for r in group)
    counts = np.array([[[z['paid'] for z in r['results']] for r in group] for group in groups])
    reached = (counts==4).sum(axis=1)
    loss = reached[:,0]-reached[:,1]
    cost = bool(loss.sum()>=3 and loss.min()>0)
    print(counts.tolist(),reached,cost)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),counts=counts.tolist(),reached=reached.tolist(),
        cost=cost,cpu=sum(r['cpu'] for group in groups for r in group),
        files={path(i,j).name:_hash(path(i,j)) for i in INDEX for j in range(6)}))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
