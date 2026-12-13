"""Do the same opening losses survive adding the public external image?"""
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.setrecursionlimit(5000)

from . import tt2257_wrist_cross_audit as audit
from .tt4_transfer_trial import _read, _write, _hash

S,G,X = audit.S,audit.G,audit.cross
R = G.rig
ROOT = Path('artifacts/tt2258_first_reply')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (audit,X,R,R.C,R.C.eye)]
    files += [Path(__file__),X.FIT,X.PLAN,audit.SUMMARY,S.PLAN,
              *map(audit.path,range(G.N)),*map(S.path,range(G.N))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Historical first legal arm reply or arm fault on all eight TT2251 '
        'starts. Hold pregame memory, stance, TT2256 calibration and camera mount '
        'fixed. Replace TT1440 with TT1175 hybrid vision, public external and wrist '
        'RGB. Repeat every game and require exact equality. Recount and check '
        'identical opening events. Test how many of four immediate failures '
        'recover, report all losses. This changes the estimator and image supply. '
        'No attribution to one factor in isolation.',
        gate='If at least three recover with no new loss investigate wrist range '
        'and timing relative to same-shot hybrid. Otherwise separate common faults.'))


def path(i):
    return ROOT/f'game-{i}.json.gz'


def play(env,deck,i):
    player = S.pilot.player()
    player.restore(S.start(i))
    memory = R.C.eye.Registration(_read(X.FIT))
    points = []
    while True:
        with R.C.S.C.NEAR.local.partner.enabled([]),patch.object(R,'CAP',1):
            pt = R.point(env,deck,'common134',player,memory,i,len(points),0,float('inf'))
        points.append(pt)
        if pt['reason'] in ('cap','arm_fault'):
            break
    assert memory.checkpoint()==_read(X.FIT)
    return dict(index=i,points=points,returns=pt['score'],before=R.digest_json(S.start(i)),
                end=player.checkpoint(),fit=_hash(X.FIT),protocol=_hash(PLAN))


def run(slot):
    slot = int(slot)
    deck = S.checked()
    assert all(_hash(Path(k))==h for k,h in _read(PLAN)['pins'].items())
    with R.setup(slot,'common134') as (env,_):
        hardware = R.hardware(env[0])
        for i in range(slot,G.N,4):
            assert hardware==_read(audit.path(i))['hardware']
            g = play(env,deck,i)
            assert g==play(env,deck,i)
            _write(path(i),dict(g,hardware=hardware))
            print(i,g['returns'],flush=True)


def report():
    deck = S.checked()
    rows = []
    for i in range(G.N):
        g,w = _read(path(i)),_read(audit.path(i))
        assert g['protocol']==_hash(PLAN) and g['before']==w['before']
        assert g['hardware']==w['hardware'] and g['fit']==w['fit']
        a,_ = audit.prior.audit.audit(g,deck,1)
        b,_ = audit.prior.audit.audit(w,deck,float('inf'))
        assert a==b
        rows.append(dict(id=deck['assessment'][i]['id'],wrist=int(w['returns']>0),
                         hybrid=g['returns'],source=_hash(path(i)),
                         commands=sum(len(p['actions']) for p in g['points'])))
    saved = sum(r['hybrid']>r['wrist'] for r in rows)
    lost = sum(r['hybrid']<r['wrist'] for r in rows)
    return dict(plan=_hash(PLAN),games=rows,commands=sum(r['commands'] for r in rows),
                saved=saved,lost=lost,passed=saved>=3 and lost==0)


def review():
    d = report()
    _write(ROOT/'summary.json',d)
    print(d)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
