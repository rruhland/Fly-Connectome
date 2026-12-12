"""Historical bounded test on TT1054, carrying motor memory across all starts."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from . import tt1054_wrist_streaks as T, tt1123_wrist_phase as P
from .tt462_streak_witness import court, native_stats, motor
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

L, C, R = P.L, P.C, P.R
CAP = 4
ROOT = Path('artifacts/tt1124_wrist_transfer')
PLAN = ROOT/'protocol.json'


def design():
    assert _read(P.ROOT/'summary.json')['advance']
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = [Path(__file__), Path(T.__file__), Path(T.match.__file__), Path(R.__file__),
            P.PLAN, P.FIT, P.ROOT/'summary.json', T.PLAN, C.START, L.player.DEFAULT,
            *(T.path('wrist',i) for i in range(T.N))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in pins},
        test=list(range(T.N)), cap=CAP, method='Historical TT1054 wrist-only panel. Use '
        'TT1123 frozen sensor as tested on TT1052. Start from TT937 pre-confirmation '
        'and TT1051 camera memory. Carry motor learning across the eight starts. '
        'Use the same assignments and TT462 continuations. End each at four paid '
        'legal returns or arm fault. Compare to first four paid returns of TT1054 '
        'wrist, whose motor also saw later returns before subsequent starts. '
        'These are restricted counts. They do not estimate complete streak length.',
        signal='At least four additional returns, fewer immediate failures and '
        'more starts reaching the cap than the historical wrist.'))


def path(i):
    return ROOT/f'wrist-{i:02}.json.gz'


def checked():
    P.checked()
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    assert p['cap']==CAP
    return _read(T.PLAN)['deck'],p['test']


def play(env,deck,i,j,prior,agent,memory):
    card,shot = T.match.serve(deck,i,j)
    with patch.object(C,'point',return_value=dict(card=card,shot=shot)),patch.object(L,'CAP',CAP-prior):
        row = L.live(env,'wrist',i,agent,memory)
    counter = T.match.PointCounter(prior)
    counter.observe(env[0].events)
    assert counter.count==prior+row['score']
    if row['capped']:
        reason = 'cap'
    else:
        reason = counter.finish()['reason']
    return dict(**row,card=card,shot=shot,point_index=j,reason=reason)


def run(core):
    deck, test = checked()
    with C.world(core) as env,patch.object(L,'WristOnly',P.WristPhase):
        agent = L.player.OnlinePlayer()
        memory = C.eye.Registration(_read(C.START))
        for i in test:
            state = digest_json(agent.checkpoint())
            if path(i).exists():
                d = _read(path(i))
                assert d['protocol']==_hash(PLAN) and d['before']==state
                agent.restore(d['end'])
                continue
            points,score = [],0
            while True:
                row = play(env,deck,i,len(points),score,agent,memory)
                score += row['score']
                points.append(row)
                if row['reason'] in ('cap','arm_fault'):
                    break
            assert memory.checkpoint()==_read(C.START)
            _write(path(i),dict(protocol=_hash(PLAN),index=i,before=state,points=points,
                                returns=score,end=agent.checkpoint()))
            print(i,score,len(points),row['reason'],flush=True)
    report()


def stats(counts):
    return dict(counts=counts,total=sum(counts),median=median(counts),zeros=counts.count(0),
                caps=counts.count(CAP))


def report():
    deck, test = checked()
    old,new,pins = [],[],{}
    previous = _read(L.player.DEFAULT)
    for i in test:
        prior = _read(T.path('wrist',i))
        old.append(min(T.match.verify_stream(prior,deck,i),CAP))
        d = _read(path(i))
        assert d['protocol']==_hash(PLAN) and d['before']==digest_json(previous) and d['index']==i
        previous = d['end']
        pins[str(path(i))] = _hash(path(i))
        count = 0
        for j,r in enumerate(d['points']):
            assert T.match.serve(deck,i,j)==(r['card'],r['shot']) and j==r['point_index']
            assert all(v==(-1)**k for k,(_,v) in enumerate(r['awards']))
            assert r['score']==sum(v==1 for _,v in r['awards'][1:])
            count += r['score']
            assert count<=CAP and r['capped']==(count==CAP)
            assert (r['reason'] in ('cap','arm_fault'))==(j+1==len(d['points']))
        assert count==d['returns']
        new.append(count)
    a,b = stats(old),stats(new)
    signal = b['total']-a['total']>=4 and b['zeros']<a['zeros'] and b['caps']>a['caps']
    print(a,b,signal,flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),pins=pins,stock=a,rebound=b,signal=signal))


def verify():
    """Reissue commands with a second native court, independent of the camera."""
    deck, test = checked()
    old = _read(C.board.MODEL)['winner']['spec']
    axes = np.array(old['axes'])@Rotation.from_rotvec(C.TURN,degrees=True).as_matrix()
    ready = _read(C.S.C.NEAR.source.PLAN)['ready']
    rows = []
    with (C.board.builder(dict(old,axes=axes.tolist())), C.S.C.speed.fast_court(),
          court(ready) as (a,_),patch.object(C.S.M.C.core,'draw',C.source.E.W.A.DRAW)):
        a.max_steps = 10000
        a.model.camera(C.WRIST_CAMERA).fovy[0] = C.FOV
        sources = [P.P.LIVE, P.LIVE, *(path(i) for i in test)]
        for source in sources:
            data = _read(source)
            for r in data.get('records',data.get('points')):
                if 'point_index' in r:
                    card,shot = T.match.serve(deck,r['index'],r['point_index'])
                else:
                    game = C.point(r['index'])
                    card,shot = game['card'],game['shot']
                tape = np.asarray(r['actions'])
                assert np.max(abs(tape))<=.8 and np.max(abs(tape[:,5]))<1.e-10
                with C.S.C.NEAR.local.partner.enabled([]):
                    a.launch(shot,card=card)
                    a.partner.reset(seed=card['seed'])
                    for k,u in enumerate(tape):
                        assert a.joints.tolist()==r['trace'][k]['q']
                        _,_,end,cap,_ = a.exchange(u,motor.MP.FAR_COMMAND)
                        assert not cap and (not end or k+1==len(tape))
                assert end or r['capped']
                assert digest_json(a.events)==r['events']
                stats = native_stats(a.events,truncated=not end)
                assert stats['near']==r['score']
                assert stats['near']==sum(bool(p['near_landed']) for p in a.point_placements()['delivered'])
                rows.append(dict(source=str(source),sha256=_hash(source),events=r['events'],
                                 controls=len(tape),score=r['score']))
                print(source,r['index'],r['score'],flush=True)
    _write(ROOT/'replay.json',dict(protocol=_hash(PLAN),rows=rows,
                                   controls=sum(r['controls'] for r in rows)))


if __name__=='__main__':
    arg = ArgumentParser()
    arg.add_argument('stage',choices=('design','run','report','verify'))
    arg.add_argument('--core',type=int,default=1)
    opts = arg.parse_args()
    if opts.stage=='run':
        run(opts.core)
    else:
        globals()[opts.stage]()
