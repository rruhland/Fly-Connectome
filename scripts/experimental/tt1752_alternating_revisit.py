"""Alternate TT1750 drops and TT1296 historical table games on one player."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import tt1296_shared_revisit as V, tt1750_changed_contact as P
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT = Path('artifacts/tt1752_alternating_revisit')
PLAN = ROOT/'protocol.json'
A,J,B,H,D = V.A,V.J,V.B,V.H,V.D


def pair(i):
    return V.ROOT/f'pair-{i:02}.json.gz'


def drop(seed):
    return P.ROOT/f'{seed}-span_free.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = P.check()
    files = [Path(__file__),P.PLAN,Path(P.__file__),P.ROOT/'summary.json',V.PLAN,
             V.ROOT/'summary.json',V.M.PLAN,A.END,Path(V.__file__),Path(V.T.__file__),
             Path(A.__file__),Path(A.sensor.shared.__file__)]
    cases = []
    for i in range(4):
        seed = p['seeds'][i]
        files.extend([pair(i),drop(seed)])
        cases.append(dict(index=i,seed=seed,profile=p['profiles'][i]))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cases=cases, method='Historical alternating-task retention. Start at TT1290 '
        'with TT1711 spanning prior and wider oscillator speed range. Carry '
        'one player through the first four TT1750 releases and TT1296 table '
        'assignments, alternating tasks. Re-render observations in both. '
        'Require every original command, RGB digest, event sequence and table '
        'checkpoint, and identical bounce estimates throughout. Compare with '
        'previous independent command reissue receipts. No fresh scores.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    assert p['cases']==[dict(index=i,seed=s,profile=k) for i,(s,k) in
                        enumerate(zip(P.check()['seeds'][:4],P.check()['profiles'][:4]))]
    return p


def run(slot):
    p = check()
    deck = _read(V.M.PLAN)['deck']
    player = None
    with (J.G.longer_neck(),patch.object(B.board,'drawing',H.B.drawing),
          B.env(int(slot)) as (venue,hw),B.board.builder(B.SPEC),
          patch.object(D,'PROFILES',P.PROFILES)):
        assert hw==_read(H.pilot.ROOT/'summary.json')['hardware']
        venue[0].max_steps = 1000000
        for case in p['cases']:
            i,seed = case['index'],case['seed']
            ref = _read(drop(seed))
            w = D.make_world(case['profile'],view='hybrid')
            try:
                A.X.U.configure(w,venue)
                if player is None:
                    with patch.object(P.T.K,'Fixed',P.T.Measured):
                        player = A.player(w,venue[3],'hybrid',_read(A.END)['end'],'frozen')
                    player.bounce.e = P.T.priors()['span']
                    player.bounce.lower = P.ARMS['span_free'][1]
                    assert player.checkpoint()==ref['state']
                before = player.checkpoint()
                tape,rgb = A.drop(w,player,seed,P.CAP['span_free'])
                assert before==player.checkpoint()
                assert rgb==ref['rgb'] and tape==ref['trial']
            finally:
                w.close()
            with V.opponent(venue[0]):
                game = V.game(venue,player,deck,i)
            expected = _read(pair(i))
            assert digest_json(game)==expected['control']==digest_json(expected['game'])
            assert player.checkpoint()['bounce']==before['bounce']
            _write(ROOT/f'{i}.json.gz',dict(protocol=_hash(PLAN),before=before,
                after=player.checkpoint(),game=game,rgb=rgb,trial=tape))
            print(i,tape['score'],game['returns'],flush=True)


def analyze():
    p = check()
    current = _read(A.END)['end']
    current['bounce']['e'] = P.T.priors()['span']
    tableproof = _read(V.ROOT/'summary.json')['proofs']
    proof = _read(P.ROOT/'summary.json')['rows']
    rows = []
    for case in p['cases']:
        i,seed = case['index'],case['seed']
        f = ROOT/f'{i}.json.gz'
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['before']==current
        assert z['after']['bounce']==current['bounce']
        source = drop(seed)
        control = _read(source)
        assert _hash(source)==proof[i]['span_free']['source']
        assert z['trial']==control['trial'] and z['rgb']==control['rgb']
        g = z['game']
        checks = [r for r in tableproof if r['index']==i]
        assert len(checks)==len(g['points']) and all(r['digest']==_hash(pair(i)) for r in checks)
        assert g==_read(pair(i))['game'] and digest_json(g)==_read(pair(i))['control']
        assert z['after']['table']==g['table']
        current = z['after']
        rows.append(dict(source=_hash(f),drop_ticks=z['trial']['ticks'],
                         bounces=z['trial']['score'],returns=g['returns'],
                         table_ticks=sum(len(pt['actions']) for pt in g['points'])))
    return dict(protocol=_hash(PLAN),rows=rows)


def report():
    result = analyze()
    _write(ROOT/'summary.json',result)
    print(result)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
