"""Collect optical demonstrations at onset on all earned TT1189 arrivals, with verified reissue."""
from pathlib import Path
from unittest.mock import patch
from time import process_time
import sys
from . import tt1189_early_games as N, tt904_late_coach as H
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1245_early_coach')
PLAN = ROOT/'protocol.json'


def material():
    for i,h in enumerate(_read(N.ROOT/'prior.json')['files']):
        f = N.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(f)==h
        for j,pt in enumerate(_read(f)['points']):
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                if k==0:
                    continue
                assert len(w['pre'])==14 and w['ticks'][0]['x'][4]<-.85
                case = dict(origin=str(f),id=pt['card']['id'],parent=i,point=j,leg=k,paid=c['legal'],
                    arrival=H.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
                yield dict(onset=w['t'],case=case,first=k==0,history=w['pre']+w['ticks'][:1],
                           prefix=H.digest_json(pt['actions'][:w['t']]))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    rows = list(material())
    assert len(rows)==19
    files = [Path(__file__),Path(N.__file__),Path(H.__file__),N.PLAN,H.PLAN,N.ROOT/'prior.json']
    p = _read(N.PLAN)
    pins = p['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,cases=[r['case'] for r in rows],
        method='Every TT1189 earned decision, including prior successes. '
        'Keep original movement before onset. Then let the TT904 '
        'optical planning teacher take one response. No changes in the '
        'deployed motor. Require original public prefix, arrival, signed '
        'command replay and all native outcomes to match. Use for '
        'training and diagnosis only. No censoring on low yield.',
        gate='At least five recovered losses and net three to use examples '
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
                    # TT904 adds ten to its origin and reads history[10:].
                    # Supply the actual current 15-sample optical history at onset.
                    z = H.play(dict(r,onset=r['onset']-10,history=[None]*10+r['history']))
                    assert z['onset']==r['onset']
                _write(f,dict(protocol=_hash(PLAN),i=i,cpu=process_time()-start,**z))
            z = _read(f)
            assert z['protocol']==_hash(PLAN) and z['case']==c
            assert z['history'][:15]==r['history'] and z['prefix']==r['prefix']
            assert z['replay']['commands']==H.digest_json(z['tape'])
            reports.append(dict(i=i,id=c['id'],before=c['paid'],after=z['replay']['legal'],
                                cpu=z['cpu'],digest=_hash(f)))
            print(i,c['paid'],z['replay']['legal'],round(z['cpu'],1),flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=reports))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
