"""Collect late optical demonstrations on TT1187 slow arrivals, with verified reissue."""
from pathlib import Path
from unittest.mock import patch
from time import process_time
import sys
from . import tt1187_switch_games as N, tt904_late_coach as H
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1200_switch_coach')
PLAN = ROOT/'protocol.json'


def material():
    for i,h in enumerate(_read(N.ROOT/'prior.json')['files']):
        f = N.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(f)==h
        for j,pt in enumerate(_read(f)['points']):
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                if not (c['eligibility'] or {}).get('slow'):
                    continue
                assert len(w['pre'])==14 and w['ticks'][10]['x'][4]<-.85
                case = dict(origin=str(f),id=pt['card']['id'],parent=i,point=j,leg=k,paid=c['legal'],
                    arrival=H.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
                yield dict(onset=w['t'],case=case,first=k==0,history=w['pre']+w['ticks'][:11],
                           prefix=H.digest_json(pt['actions'][:w['t']+10]))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    rows = list(material())
    assert len(rows)==13
    files = [Path(__file__),Path(N.__file__),Path(H.__file__),N.PLAN,H.PLAN,N.ROOT/'prior.json']
    p = _read(N.PLAN)
    pins = p['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,cases=[r['case'] for r in rows],
        method='Every TT1187 slow decision, including prior successes. '
        'Keep original movement before control ten. Then let the TT904 '
        'optical planning teacher take one response. No changes in the '
        'deployed motor. Require original public prefix, arrival, signed '
        'command replay and all native outcomes to match. Use for '
        'training and diagnosis only. No censoring on low yield.',
        gate='At least three recovered losses and net two to use examples '
        'for a held-launch direct learner. Otherwise investigate earlier '
        'approach or reach limits. Never call this deployed performance.'))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    rows = list(material())
    assert p['cases']==[r['case'] for r in rows]
    reports = []
    with H.S.C.speed.fast_court():
        H.C.mentor.worker([int(slot)],'teacher')
        a = H.S.M.WORLD[0][0]
        for i,r in enumerate(rows):
            f = ROOT/f'case-{i:02}.json.gz'
            c = r['case']
            def read_point(path):
                if str(path)==c['origin']:
                    return {'point':_read(path)['points'][c['point']]}
                return _read(path)
            if not f.exists():
                start = process_time()
                with (H.S.C.NEAR.local.partner.enabled([]),H.P.broadened(a),
                      patch.object(H.S.M.C.core,'draw',H.P.draw),N.S.enabled(a),
                      patch.object(H,'_read',read_point)):
                    z = H.play(r)
                _write(f,dict(protocol=_hash(PLAN),i=i,cpu=process_time()-start,**z))
            z = _read(f)
            assert z['protocol']==_hash(PLAN) and z['case']==c
            assert z['history'][:15]==r['history'][10:] and z['prefix']==r['prefix']
            assert z['replay']['commands']==H.digest_json(z['tape'])
            reports.append(dict(i=i,id=c['id'],before=c['paid'],after=z['replay']['legal'],
                                cpu=z['cpu'],digest=_hash(f)))
            print(i,c['paid'],z['replay']['legal'],round(z['cpu'],1),flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=reports))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
