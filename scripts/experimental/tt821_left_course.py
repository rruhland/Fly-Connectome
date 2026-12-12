"""Collect a disjoint left-side transfer course for the TT820 lessons."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt820_mixed_coach as C
from .tt4_transfer_trial import _read,_write,_hash

P = C.P
J = P.learner
ROOT = Path('artifacts/tt821_left_course')
PLAN = ROOT/'protocol.json'


def family(card,leg):
    return 'left' if leg else 'ordinary'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    deck = _read(J.PLAN)['deck']
    trials = [C.path(i) for i in range(len(_read(C.PLAN)['cases']))]
    available = [f for f in trials if f.exists()]
    assert sum(not _read(f)['case']['paid'] and _read(f)['replay']['legal'] for f in available)>=4
    cases = [dict(card=c,shot=deck['shots'][str(c['id'])]) for c in deck['assessment'][6:]]
    assert not {c['card']['id'] for c in cases}&{c['card']['id'] for c in _read(P.PLAN)['cases']}
    files = [Path(__file__),Path(P.__file__),Path(J.__file__),J.PLAN,P.PLAN,P.record_path(11),
             P.ROOT/'summary.json',C.PLAN,*available]
    _write(PLAN,dict(cases=cases,cpu_budget=230,start=_read(P.record_path(11))['end'],
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        design='Eighteen remaining TT811 launches after TT817. Chronological '
        'continuation of that broader practice arm. Keep all original measured '
        'openings and TT817 physical solver. Request randomized left sector and '
        'allow the normal fallback at every earned reply. One native point per '
        'launch, stop between points at 230 worker CPU seconds. Historical '
        'TT811 openings previously seen. No selection by score. No qualification.',
        gate='For left skill transfer need at least 12 new +10 projected left '
        'approaches with at least four paid and four faults. Preserve all of them '
        'and report exposure, opponent and activation outside the practice group.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    return p


def projection(x):
    return None if x is None or x[4]>=-.85 else x[0]+x[3]*(-1.53-x[1])/x[4]


def report():
    p = check()
    s = P.report()
    items = []
    for i in range(s['completed']):
        row = _read(P.record_path(i))
        q = row['point']
        for k,(w,c) in enumerate(zip(q['windows'],q['credit'],strict=True)):
            x = projection(w['ticks'][10]['x']) if len(w['ticks'])>=11 else None
            items.append(dict(i=i,k=k,projected=x,paid=c['legal'],slow=bool((c['eligibility'] or {}).get('slow'))))
    selected = [r for r in items if r['projected'] is not None and r['projected']<-.30]
    n,y = len(selected),sum(r['paid'] for r in selected)
    assert len(items)==s['practice']['deliveries']
    print(s['scores'],s['practice']['reply_rate'],n,y,flush=True)
    _write(ROOT/'course.json',dict(source=_hash(ROOT/'summary.json'),items=items,selected=selected,
        n=n,paid=y,advance=n>=12 and min(y,n-y)>=4))


if __name__=='__main__':
    arg = sys.argv[1]
    if arg=='design':
        design()
        sys.exit(0)
    with patch.multiple(P,ROOT=ROOT,PLAN=PLAN,seal=check,family=family):
        if arg=='play':
            P.play(1)
            report()
        else:
            globals()[arg]()
