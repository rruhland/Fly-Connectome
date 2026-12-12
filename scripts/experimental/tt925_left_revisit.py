"""Revisit wide left after TT892 with the complete winning player."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt900_high_exposure as B,tt905_confirmation as D,tt877_growing_skill as K,tt859_renewed_competence as U,tt864_transfer_course as X
from .tt4_transfer_trial import _read,_write,_hash

E,P,S,Q = B.E,B.P,B.S,B.Q
ROOT = Path('artifacts/tt925_left_revisit')
PLAN = ROOT/'protocol.json'


def family(card,leg):
    return 'left' if leg else 'ordinary'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    old = Path('artifacts/tt775_online_clock/protocol.json')
    deck = _read(old)['deck']
    cases = [dict(card=c,shot=deck['shots'][str(c['id'])]) for c in deck['assessment'][12:24]]
    assert len(cases)==12
    ids = {z['card']['id'] for z in cases}
    assert all(ids.isdisjoint(z['card']['id'] for z in _read(m.PLAN)['cases']) for m in (U,X,K))
    p = _read(D.PLAN)
    pins = p['pins']
    files = [Path(__file__),Path(B.__file__),Path(E.M.__file__),Path(P.__file__),D.PLAN,
             D.LAST,old,U.PLAN,X.PLAN,K.PLAN,B.PLAN]
    pins.update(_read(B.PLAN)['pins'])
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert p['start']==_read(D.LAST)['end']
    _write(PLAN,dict(cases=cases,pins=pins,rule=p['rule'],start=p['start'],
        method='Return to TT821 left requests after all TT892 standard '
        'games, original player and all learning retained. First visit '
        'to this course with TT888. Twelve historical TT775 second-half '
        'launches disjoint from TT859, TT864 and TT877 practice. One '
        'native point per launch, including partner misses. Actual '
        'TT817 broad left partner with fallback, online learning. '
        'No TT905 outcomes used or affected, no qualification credit.',
        gate='If >=20 real left cue decisions, replay paired alternate '
        'actions on the identical approaches to quantify retention and '
        'acquisition. Require >=2 net saves vs ordinary and vs cold, '
        'positive first-half advantage vs cold and no lost opening for '
        'clear earlier benefit. Require more than locked to show new '
        'online benefit and more than either label alone for both labels.'))


def path(i):
    return ROOT/f'point-{i:02}.json.gz'


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([2])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = Q.Motor(p['rule'])
    state = p['start']
    files,points = [],[]
    cpu = 0.
    left = won = wing = 0
    with (E.context('carry'),patch.object(P,'family',family),P.broadened(a),
          patch.object(S.M.C.core,'draw',P.draw),S.C.NEAR.local.partner.enabled([])):
        for i,c in enumerate(p['cases']):
            f = path(i)
            t = process_time()
            if f.exists():
                z = _read(f)
                assert z['protocol']==_hash(PLAN) and z['start']==state
                pt = z['point']
            else:
                mem = E.memory('carry',state)
                pt = E.J.T.point(c['card'],c['shot'],0,0,m,mem)
                assert pt['reason']!='timeout'
                z = dict(protocol=_hash(PLAN),i=i,start=state,end=mem.state(),point=pt)
            assert pt['card']==c['card'] and pt['shot']==c['shot']
            for req in pt['placements']['requested'][1:]:
                assert req['portfolio'][0]['sector']=='left'
            clone,trace = E.verify(dict(points=[pt]),m,E.memory('carry',state),True)
            state = clone.state()
            assert state==z['end']
            if f.exists():
                assert trace==z['trace']
            else:
                z.update(trace=trace,cpu=process_time()-t)
                E.write(f,z)
            files.append(_hash(f))
            points.append((i,pt,True))
            cpu += z['cpu']
            for v in pt['credit']:
                route = (v['eligibility'] or {}).get('route')
                if route:
                    left += 1
                    wing += route['use']
                    won += v['legal']
            print(i,pt['closing_count'],left,won,wing,round(cpu,2),flush=True)
        summary = P.summarize(points,P.coverage.calibration())
    assert left==len(state['lessons'])-len(p['start']['lessons'])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,practice=summary,
        left=left,won=won,wing=wing,advance=left>=20,cpu=cpu))


if __name__=='__main__':
    globals()[sys.argv[1]]()
