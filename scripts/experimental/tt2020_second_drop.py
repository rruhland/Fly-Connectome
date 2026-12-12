"""Test carryover on the next release without presenting a dynamics identifier."""
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2000_height_memory as H
from .tt4_transfer_trial import _read,_write,_hash

T,A = H.T,H.A
ROOT = Path('artifacts/tt2020_second_drop')
PLAN = ROOT/'protocol.json'
JOBS = list(zip(range(2020121201,2020121205),H.PROFILES,strict=True))
ROLES = ['motor','reset','rotated','locked']


def design():
    ROOT.mkdir()
    p = _read(H.PLAN)
    src = H.ROOT/'summary.json'
    s = _read(src)
    carry = []
    paths = [Path(__file__),H.PLAN,src]
    for r in s['rows']:
        f = H.ROOT/f"{r['profile']}-motor.json.gz"
        paths.append(f)
        assert _hash(f)==r['motor']['sha']
        carry.append(_read(f)['state']['e'])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths})
    p.update(carry=carry,jobs=JOBS,roles=ROLES,
        method='After each TT2000 motor drop, keep only the last optical response. '
        'Start a fresh drop in the same hidden physics with new release and wind seed. '
        'Motor uses the retained estimate, reset uses table prior, rotated takes '
        'the preceding independent run in cyclic order. All three continue TT2000 '
        'adaptation. Locked carries the same response without further height updates. '
        'Reset optical tilt and all other transient state. No physics ID supplied. '
        '270 commands and consecutive scoring as before.',
        gate='Require at least as many ten-flight runs as reset and 20 percent lower '
        'first-rise error. For evidence of physics specificity require also beating '
        'rotated on first-rise error without fewer ten-flight runs. Compare matched '
        'flights two to ten against locked. No selection of release outcome.')
    _write(PLAN,p)


def player(current,other):
    def make(nominal,limits,lens,role):
        actor = H.player(nominal,limits,lens,'static' if role=='locked' else 'motor')
        if role!='reset':
            actor.bounce.e = other if role=='rotated' else current
        return actor
    return make


@contextmanager
def study(slot):
    carry = _read(PLAN)['carry']
    with patch.multiple(T,ROOT=ROOT,PLAN=PLAN,PROFILES=H.PROFILES,JOBS=[JOBS[slot]],ROLES=ROLES,
                        player=player(carry[slot],carry[slot-1])):
        yield


def report():
    rows = []
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    assert p['carry']==[r['motor']['final']['e'] for r in _read(H.ROOT/'summary.json')['rows']]
    for i in range(len(JOBS)):
        with study(i):
            r, = A.report()['rows']
        assert r['motor']['rises'][:1]==r['locked']['rises'][:1]
        rows.append(r)
    scores = {}
    for k in ROLES:
        first = [abs(r[k]['rises'][0]-120) for r in rows if r[k]['count']]
        scores[k] = dict(ten=sum(r[k]['count']>=10 for r in rows),
            counts=[r[k]['count'] for r in rows],mae=mean(first) if len(first)==len(rows) else None,
            commands=sum(r[k]['ticks'] for r in rows),gap=min(r[k]['gap'] for r in rows))
    paired = {k:[abs(v-120) for r in rows for v in r[k]['rises'][1:min(
        10,r['motor']['count'],r['locked']['count'])]] for k in ('motor','locked')}
    a,b,c,d = scores.values()
    passed = a['ten']>=b['ten'] and None not in (a['mae'],b['mae']) and a['mae']<=.8*b['mae']
    return dict(plan=_hash(PLAN),rows=rows,stats=scores,pairs=len(paired['motor']),
        matched={k:mean(v) if v else None for k,v in paired.items()},passed=passed,
        specific=passed and a['ten']>=c['ten'] and c['mae'] is not None and a['mae']<c['mae'])


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    elif sys.argv[1]=='run':
        with study(int(sys.argv[2])):
            T.run(0)
    else:
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['stats'],s['matched'],s['passed'],s['specific'])
