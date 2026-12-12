"""Matched teacher lessons on short lateral trajectories plus nearby successful strokes."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt783_cross_roster as X, tt765_slow_teacher as T
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

ROOT = Path('artifacts/tt793_matched_lessons')
PLAN = ROOT/'protocol.json'


def material():
    rows = []
    for i,card in enumerate(_read(X.PLAN)['deck']['assessment']):
        f = Path(_read(X.path('transfer',i))['origin'])
        g = _read(f)
        if card['exposure']!='lateral' or g['returns']>=30:
            continue
        pairs = []
        for j,pt in enumerate(g['points']):
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                if c['eligibility'].get('slow'):
                    continue
                a = T.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
                case = dict(origin=str(f),point=j,leg=k,parent=i,paid=c['legal'],arrival=a,
                            id=card['id'],exposure=card['exposure'])
                pairs.append(dict(case=case,history=w['pre']+w['ticks'][:11],
                    first=k==0 and not pt['opening_count'],onset=w['t'],
                    prefix=digest_json(pt['actions'][:w['t']+10])))
        if not pairs or pairs[-1]['case']['paid']:
            continue
        def key(r):
            return np.array(r['history'][24]['x'])/[.2,.1,.06,.7,.6,.7]
        fault = pairs.pop()
        assert pairs and all(r['case']['paid'] for r in pairs)
        rows += [fault,min(pairs,key=lambda r:np.linalg.norm(key(fault)-key(r)))]
    assert len(rows)==18 and len({r['case']['arrival'] for r in rows})==18
    return rows


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    rows = material()
    tasks = [dict(i=i,case=r['case'],t=r['onset'],cost=r['onset']+450) for i,r in enumerate(rows)]
    files = [Path(m.__file__) for m in (X,T,T.C.mentor,T.O)]
    files += [Path(__file__),X.PLAN,X.ROOT/'summary.json',T.C.mentor.PLAN,T.C.mentor.BANK]
    files.extend(Path(r['case']['origin']) for r in rows)
    files.extend(X.path('transfer',i) for i in range(24))
    _write(PLAN,dict(jobs=T.R.assign(tasks),pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Historical TT783 ordinary strokes ending a lateral streak before 30. '
        'For each select the nearest earlier ordinary win from that same game using '
        'standardized optical position and velocity at cue +10. These retrospective '
        'pairs are a practice set only. Switch at original cue, before the selection '
        'measurement, and record the frozen TT476 teacher from the exact same body and '
        'incoming history. Replay each suffix with the native referee. No TT786 cases.',
        gate='Seek at least six of nine repairs while losing <=1 matched win. Count '
        'successful controls separately. Do not promote a deployed policy from this test.'))


def report():
    p = T.check()
    rows = material()
    results = []
    for i,row in enumerate(rows):
        z = _read(T.path(i))
        assert z['protocol']==_hash(PLAN) and z['case']==row['case'] and z['i']==i
        assert z['history'][:15]==row['history'][:15]
        c = z['case']
        g = _read(Path(c['origin']))
        assert z['prefix']==digest_json(g['points'][c['point']]['actions'][:z['onset']])
        results.append(z)
    a,b = [T.stats(results[j::2]) for j in range(2)]
    print(a,b)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),faults=a,wins=b,
        advance=a['save']>=6 and b['loss']<=1,cpu=sum(z['cpu'] for z in results),
        files=[_hash(T.path(i)) for i in range(len(rows))]))


if __name__=='__main__':
    cmd = sys.argv[1]
    with patch.multiple(T,ROOT=ROOT,PLAN=PLAN,material=material):
        globals()[cmd]() if cmd in ('design','report') else T.run(int(cmd))
