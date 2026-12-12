"""Compare effect of rapidly switching physical replies at fixed opening assignments."""
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt1186_rapid_control as L,tt1180_switch_partner as S
from .tt4_transfer_trial import _read,_write,_hash

T,G = L.T,L.G
ROOT = Path('artifacts/tt1187_switch_games')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(L.PLAN)
    files = [Path(__file__),Path(S.__file__),L.PLAN,L.ROOT/'summary.json',L.ROOT/'prior.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(method='TT1186 identical roster, policy, memory and opening '
        'physics. TT1180 partner only during replies. All 12 through actual '
        'arm failure, earlier point scores preserved over partner errors. '
        'Run separately and carry the direct policy online in order. '
        'Measure all TT1185 transitions from actual deliveries, report '
        'fallback and repeated changes. Apply TT1186 gate unchanged. '
        'These are paired historical openings, with live downstream '
        'changes. No near learner receives partner information.')
    _write(PLAN,p)


@contextmanager
def course(a):
    with T.course(a),S.enabled(a):
        yield


def run(slot):
    summarize = G.P.summarize
    def actual(points,grid):
        c = summarize(points,grid)
        del c['by_request']  # The old scheduled families do not apply.
        return c
    with (patch.multiple(G,ROOT=ROOT,PLAN=PLAN,ROLES=('prior',),INDICES=list(range(L.N)),
                         motor=T.motor,Memory=T.Memory,context=course,check_families=S.check_game),
          patch.object(G.P,'summarize',actual)):
        G.run('prior',int(slot))


def opening(g):
    pt = g['points'][0]
    delivered = pt['placements']['delivered']
    r = delivered[0] if delivered else {}
    return pt['card'],pt['shot'],*[r.get(k) for k in ('far_contact','near_bounce','receive_line')]


def report():
    with patch.multiple(L,ROOT=ROOT,PLAN=PLAN):
        L.report()
    new = _read(ROOT/'summary.json')
    base = _read(L.ROOT/'summary.json')
    ref = _read(L.ROOT/'prior.json')
    count = Counter()
    matches = []
    for i,h in enumerate(ref['files']):
        path = L.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(path)==h
        a = _read(path)
        b = _read(ROOT/path.name)
        S.check_game(b)
        if i==0:
            assert a['start']==b['start']
        matches.append(opening(a)==opening(b))
        for pt in b['points']:
            for d in pt['placements']['delivered'][1:]:
                r = pt['placements']['requested'][d['leg']]
                count[r['selected_sector']] += 1
    def share(s):
        x = s['switches']
        return x['multiple'][1]/max(1,x['ongoing'][1])
    x = new['switches']
    change = share(new)-share(base)
    actual = _read(ROOT/'prior.json')['coverage']['actual']
    advance = bool(all(matches) and change>=.10 and x['cross'][1] and
                   x['changes']['pace'][1] and new['rate']>=.99)
    print(matches,count,change,actual,advance)
    _write(ROOT/'comparison.json',dict(new=_hash(ROOT/'summary.json'),
        base=_hash(L.ROOT/'summary.json'),openings=matches,selection=dict(count),
        multiple_change=change,actual=actual,advance=advance))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
