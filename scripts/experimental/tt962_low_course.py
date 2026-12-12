"""Isolate physical forward-low practice on historical assignments after TT957."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import sys
from . import tt959_low_feedback as L
from .tt4_transfer_trial import _read,_write,_hash

F,G,Y = L.F,L.G,L.F.Y
ROOT = Path('artifacts/tt962_low_course')
PLAN = ROOT/'protocol.json'
DECK = ROOT.parent/'tt811_fresh_intercept/protocol.json'
IDS = list(range(12,24))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(F.PLAN)
    last = F.ROOT/'early-23.json.gz'
    assert _hash(last)==_read(F.ROOT/'early.json')['files'][-1]
    deck = _read(DECK)['deck']
    assert not set(p['deck']['fingerprints'].values()).intersection(deck['fingerprints'].values())
    files = [Path(__file__),DECK,F.PLAN,F.ROOT/'early.json',last,L.PLAN,L.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],deck=deck,start=_read(last)['end'],indices=IDS,
        method='Last 12 historical TT811 assignments as a focused course. '
        'Original ordinary openings and continuous forward low requests '
        'on every earned reply with fallback. Continue TT957 early player '
        'without applying the unsuccessful TT959 or TT961 adjustments. '
        'Measure actual failures and practice opportunities with projection '
        'under 1.02 m. All streaks through actual failure. Training only.',
        gate='At least 12 low camera cues with at least six faults, and '
        '>=98% partner replies, to use as a focused practice course. '
        'Otherwise use mixed practice only. Record real contacts too.'))


def low(card,leg):
    return 'forward_low' if leg else 'ordinary'


def check(g):
    for pt in g['points']:
        for req in pt['placements']['requested']:
            if req['leg']:
                assert req['portfolio'][0]['sector']=='forward_low'
            else:
                assert 'portfolio' not in req


@contextmanager
def course(a):
    with Y.course(a),patch.object(G.P,'family',low):
        yield


def run():
    with patch.multiple(G,ROOT=ROOT,PLAN=PLAN,INDICES=IDS,ROLES=('early',),context=course,
                        motor=Y.motor,check_families=check):
        G.run('early',3)


def report():
    s = _read(ROOT/'early.json')
    cues = []
    for i,h in zip(IDS,s['files'],strict=True):
        f = ROOT/f'early-{i:02}.json.gz'
        assert _hash(f)==h
        g = _read(f)
        check(g)
        for j,pt in enumerate(g['points']):
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                v = L.H.view(w['ticks'][10]['x']) if len(w['ticks'])>10 else None
                if v is not None and v[2]<1.02:
                    cues.append(dict(i=i,j=j,k=k,view=v.tolist(),paid=c['legal']))
    lost = sum(not r['paid'] for r in cues)
    ok = len(cues)>=12 and lost>=6 and s['coverage']['reply_rate']>=.98
    print(s['stats'],len(cues),lost,s['coverage']['actual'],s['coverage']['reply_rate'],ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),report=_hash(ROOT/'early.json'),
                                   cues=cues,lost=lost,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
