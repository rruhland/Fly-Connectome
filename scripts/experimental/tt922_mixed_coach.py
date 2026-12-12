"""Measure how much the existing training teacher can supply on mixed errors."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt921_mixed_receipts as A
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

G,S,P = A.G,A.S,A.P
L = G.H.U.L
ROOT = Path('artifacts/tt922_mixed_coach')
PLAN = ROOT/'protocol.json'


def samples():
    for r in _read(A.ROOT/'summary.json')['rows']:
        if r['legal']:
            continue
        f = G.path('combined',r['i'])
        pt = _read(f)['points'][r['j']]
        k = r['leg']
        w = pt['windows'][k]
        assert not pt['credit'][k]['legal']
        c = dict(origin=str(f),id=pt['card']['id'],parent=r['i'],leg=k,point=r['j'],
            paid=False,choice=r['choice'],high=r['high'],
            arrival=L.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
        yield dict(onset=w['t'],case=c,first=False,history=w['pre']+w['ticks'][:11],
                   prefix=digest_json(pt['actions'][:w['t']+10]))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = _read(A.PLAN)['pins']
    files = [Path(__file__),Path(L.T.__file__),A.PLAN,A.ROOT/'summary.json',G.ROOT/'summary.json']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    cases = [r['case'] for r in samples()]
    assert len(cases)==12
    _write(PLAN,dict(pins=pins,cases=cases,
        method='Use all 12 arm failures of TT919 combined. At original '
        'onset give the public TT476 teacher the current observations, '
        'with original actions up to this point. Verify same receipt and '
        'independently reissue the native reward. Diagnose availability '
        'of successful lessons across different shot families. '
        'Retrospective diagnosis only, no qualification.',
        gate='If at least six successful lessons and at least two for '
        'direct forward low or supported high, compare across-launch '
        'learning. Otherwise change the source of corrective signals.'))


def path(i):
    return ROOT/f'lesson-{i:02}.json.gz'


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    records = []
    with S.C.speed.fast_court():
        L.C.mentor.worker([2],'teacher')
        a = S.M.WORLD[0][0]
        for i,r in enumerate(samples()):
            f = path(i)
            assert r['case']==p['cases'][i]
            if not f.exists():
                now = process_time()
                with (patch.object(P,'family',G.Z.family),S.C.NEAR.local.partner.enabled([]),
                      P.broadened(a),patch.object(S.M.C.core,'draw',P.draw)):
                    z = L.T.play(r)
                _write(f,dict(protocol=_hash(PLAN),i=i,cpu=process_time()-now,**z))
            z = _read(f)
            assert z['protocol']==_hash(PLAN) and z['case']==r['case']
            assert z['history'][:15]==r['history'][:15]
            assert z['replay']['commands']==digest_json(z['tape'])
            records.append(z)
            print(i,z['case']['choice'],z['replay']['legal'],round(z['cpu'],1),flush=True)
    wins = [z['case'] for z in records if z['replay']['legal']]
    hi,lo = sum(c['high'] for c in wins),sum(c['choice']=='forward_low' for c in wins)
    ok = len(wins)>=6 and max(hi,lo)>=2
    print(len(wins),hi,lo,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=L.T.stats(records),high=hi,low=lo,
        cpu=sum(z['cpu'] for z in records),files=[_hash(path(i)) for i in range(len(records))],advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
