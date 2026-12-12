"""Which defenses really changed the trajectory of an earned reply?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2070_guard_games as P
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2071_guard_audit')
F = P.F


def detail(p,old):
    for r in p['placements']['requested'][1:]:
        if r.get('selected_sector')!='wide_defense':
            continue
        note,k = r['wide_defense'],r['leg']
        d = p['placements']['delivered'][k]
        sep = next(e for e in p['events'] if e.get('collider')=='rival_racket' and
                   e['time']>=d['far_contact']['time'])
        assert sep['time']<=d['near_bounce']['time']
        raw = np.array([sep[t] for t in ('ball','velocity','spin')])
        np.testing.assert_allclose(raw,note['departure'],rtol=0,atol=1.e-7)
        assert note['qualified']>0 and note['proof']['inward_mps']>0
        # An earlier guard or player change can already have altered this rally.
        matched = False
        if old and p['shot']==old['shot']:
            before = [e for e in p['events'] if e['time']<d['far_contact']['time']]
            pivot = max(j for j,e in enumerate(before) if e['kind']=='legal_return')
            matched = before[:pivot+1]==old['events'][:pivot+1]
        prior_miss = matched and len(old['placements']['delivered'])==k and old['reason']=='opponent_miss'
        yield dict(launch=p['card']['id'],leg=k,matched=matched,recovered=prior_miss,
            candidates=note['qualified'],returned=p['credit'][k]['legal'],atlas=note['proof']['atlas'],
            x=d['near_bounce']['ball'][0],depth=-d['near_bounce']['ball'][1])


def report():
    with P.study():
        s = P.A.report()
    paths = [Path(__file__),Path(P.__file__),Path(P.Z.__file__)]
    active = []
    for mode,d in s['summary'].items():
        cases,missing = [],[]
        for i in range(12):
            src = F.ROOT/mode/f'fixed-{i:02}.json.gz'
            paths.append(src)
            old = _read(src)
            game = _read(P.ROOT/mode/src.name)
            assert game['points'][0]['shot']==old['points'][0]['shot']
            assert game['complete'] and game['points'][-1]['reason']=='arm_fault'
            for j,p in enumerate(game['points']):
                ref = old['points'][j] if j<len(old['points']) else None
                cases.extend(detail(p,ref))
                if p['reason']=='opponent_miss':
                    e = next(e for e in reversed(p['events']) if e.get('collider')=='table')
                    missing.append(dict(launch=p['card']['id'],separation=e,
                        terminal=p['terminal'],preview=p['placements']['requested'][-1].get('defense',{}).get('preview')))
            if i==2 and mode=='online':
                assert [pt['card']['id'] for pt in old['points']]==[7267,7889,5792]
                assert [pt['card']['id'] for pt in game['points']]==[7267]
        assert d['stats']['total']==d['answered']+len(missing)
        d.update(wide_defense=cases,missing=missing)
        active.extend(r['launch'] for r in cases if r['recovered'])
    s['pins'].update(F.W.T.G.B.A.pins(paths))
    s['recoveries'] = sorted(set(active))
    s['guard_passed'] = {7267,4537}<=set(active) and all(d['rate']>=.99 for d in s['summary'].values())
    return s


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['net'],s['recoveries'],s['guard_passed'])
    for k,v in s['summary'].items():
        print(k,v['stats'],v['bounce']['repeated'],v['answered'],
            [(r['launch'],r['matched'],r['recovered'],r['returned']) for r in v['wide_defense']])
