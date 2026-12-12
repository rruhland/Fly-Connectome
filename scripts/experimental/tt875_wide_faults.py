"""Measure remaining teacher authority on all terminal faults after left practice."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt873_extended_games as X, tt820_mixed_coach as B
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

P,T,S = X.P,B.T,X.S
ROOT = Path('artifacts/tt875_wide_faults')
PLAN = ROOT/'protocol.json'


def material(i):
    f = X.path(i)
    g = _read(f)
    pt = g['points'][-1]
    k = len(pt['credit'])-1
    w,c = pt['windows'][k],pt['credit'][k]
    assert not c['legal'] and pt['reason']=='arm_fault'
    x = w['ticks'][0]['x']
    projected = x[0]+x[3]*(-1.53-x[1])/x[4]
    wing = (c['eligibility'].get('route') or {}).get('use',False)
    case = dict(origin=str(f),point=len(g['points'])-1,parent=i,leg=k,paid=False,
        projected=projected,wing=wing,
        arrival=T.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
    return dict(onset=w['t'],case=case,first=k==0,history=w['pre']+w['ticks'][:11],
                prefix=digest_json(pt['actions'][:w['t']+10]))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (X,P,B,T,T.O,T.C,T.C.mentor)]
    files += [Path(__file__),X.PLAN,X.ROOT/'summary.json',T.C.mentor.PLAN,T.C.mentor.BANK]
    files.extend(X.path(i) for i in range(X.N))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cases=[material(i)['case'] for i in range(X.N)],
        method='Every TT873 terminal fault. Replay the prefix through the first '
        'cue on native court, same mixed partner, apply TT476 coach from onset '
        'and reissue. Diagnostic with hindsight, no qualification credit. '
        'Acquisition only. Keep both successful and failed teacher attempts.',
        gate='Require six or more legal for new mixed motor training. Pursue an '
        'individual side only with >=3 saves there. Count authority on shots the '
        'existing specialist attempted. No sweep if coach cannot help.'))


def path(i):
    return ROOT/f'example-{i:02}.json.gz'


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    rows = []
    with S.C.speed.fast_court():
        T.C.mentor.worker([4],'teacher')
        a = S.M.WORLD[0][0]
        for i,c in enumerate(p['cases']):
            f = path(i)
            if not f.exists():
                r = material(i)
                now = process_time()
                with (S.C.NEAR.local.partner.enabled([]),P.broadened(a),
                      patch.object(S.M.C.core,'draw',P.draw)):
                    result = T.play(r)
                _write(f,dict(protocol=_hash(PLAN),i=i,cpu=process_time()-now,**result))
            z = _read(f)
            assert z['protocol']==_hash(PLAN) and z['case']==c
            assert z['history'][:15]==material(i)['history'][:15]
            assert z['replay']['commands']==digest_json(z['tape'])
            print(i,c['wing'],round(c['projected'],2),z['replay']['legal'],round(z['cpu'],2),flush=True)
            rows.append(z)
    sets = dict(all=rows,wing=[z for z in rows if z['case']['wing']],
                left=[z for z in rows if z['case']['projected']<-.30],
                right=[z for z in rows if z['case']['projected']>.30])
    stats = {k:T.stats(s) for k,s in sets.items()}
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=stats,cpu=sum(z['cpu'] for z in rows),
        files=[_hash(path(i)) for i in range(X.N)],advance=stats['all']['save']>=6,
        sides=[k for k in ('left','right') if stats[k]['save']>=3]))


if __name__=='__main__':
    globals()[sys.argv[1]]()
