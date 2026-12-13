"""Uncapped wrist-only rallies carrying the online motor across starts."""
from pathlib import Path
import sys
from unittest.mock import patch

if __name__ == '__main__':
    sys.setrecursionlimit(5000)

from . import tt2250_wrist_table as pilot
from .tt4_transfer_trial import _hash, _read, _write

G, W = pilot.G, pilot.witness
ROOT = Path('artifacts/tt2251_wrist_streaks')
PLAN = ROOT/'protocol.json'
SEED = 22511212


def path(i):
    return ROOT/f'game-{i}.json.gz'


def evidence(i):
    return ROOT/f'replay-{i}.json.gz'


def design():
    earlier = pilot.checked()
    scores = [_read(pilot.path(i))['returns'] for i in range(G.N)]
    assert sum(scores)>=10 and scores.count(0)<=2
    ROOT.mkdir()
    with patch.multiple(G.registry, ROOT=ROOT, SEED=SEED, N=G.N):
        deck, count, sources = G.registry.allocate()
    _write(ROOT/'sources.json.gz', sources)
    ids = set(deck['fingerprints'].values())
    assert len(ids)==G.N+16 and ids.isdisjoint(earlier['fingerprints'].values())
    files = [Path(__file__), pilot.PLAN, ROOT/'sources.json.gz', *map(pilot.path,range(G.N))]
    _write(PLAN, dict(seed=SEED, deck=deck, allocator_files=count, pilot=scores,
        pins={str(f):_hash(f) for f in files},
        method='Eight new measured TT478 assignments via TT1126. Same TT2250 '
        'wrist-only calibration, assembly, camera, motor and stance. Carry motor '
        'across all assignments. No return cap. Count only legal arm replies to '
        'playable balls. Resume after opponent loss. Each game ends on arm fault. '
        'Verify every action and image separately. Small standard development panel.',
        gate='Seek at most one immediate failure and median at least three before '
        'expanding. Compare frozen commands under identical public observations.'))


def checked():
    pilot.checked()
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    return p['deck']


def start(i):
    return _read(path(i-1))['end'] if i else _read(G.pairs.START)


def run():
    if not PLAN.exists():
        design()
    deck = checked()
    with G.rig.setup(0,'common134') as (env,_):
        hardware = G.rig.hardware(env[0])
        assert hardware == _read(pilot.path(0))['hardware']
        assert pilot.target.baseline.survey(env[4]) == _read(pilot.target.ROOT/'survey.json')
        env[0].max_steps = 1000000
        with patch.object(G.panel.phase.L,'WristOnly',G.TRACKERS['retained']):
            for i in range(G.N):
                if path(i).exists():
                    assert _read(path(i))['protocol']==_hash(PLAN)
                    continue
                game = G.panel.play(env,pilot.FIT,pilot.player(),start(i),deck,'retained',
                                    i,None,float('inf'))
                assert game['points'][-1]['reason']=='arm_fault'
                _write(path(i),dict(game,protocol=_hash(PLAN),hardware=hardware))
                print(i,game['returns'],G.rig.cpu(),flush=True)


def verify(slot):
    import time
    slot = int(slot)
    checked()
    with G.rig.setup(slot+1,'common134') as (env,_):
        env[0].max_steps = 1000000
        limits = [v.tolist() for v in env[5]]
        for i in range(slot,G.N,3):
            for _ in range(600):
                if path(i).exists():
                    break
                time.sleep(1)
            game = _read(path(i))
            assert game['protocol']==_hash(PLAN)
            assert game['hardware']==G.rig.hardware(env[0])
            actor = pilot.player()
            actor.restore(start(i))
            records = []
            for point in game['points']:
                rec = W.replay(env,pilot.FIT,point)
                W.reconstruct(actor,rec,point,limits)
                records.append(rec)
            assert game['end']==actor.checkpoint()
            _write(evidence(i),dict(source=_hash(path(i)),limits=limits,records=records))
            print(i,G.rig.cpu(),flush=True)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
