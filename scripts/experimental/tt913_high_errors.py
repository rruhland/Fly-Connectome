"""Find out if the new high-skill failures are still correctable at the public cue."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt910_high_transfer as V
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

L,H,S,P = V.U.L,V.H,V.S,V.P
ROOT = Path('artifacts/tt913_high_errors')
PLAN = ROOT/'protocol.json'


def samples():
    for i,k,won in _read(V.ROOT/'summary.json')['results']['paired']['cues']:
        if won:
            continue
        f = V.path('paired',i)
        pt = _read(f)['point']
        w = pt['windows'][k]
        assert not pt['credit'][k]['legal'] and L.high(w['ticks'][10]['x'])
        case = dict(origin=str(f),id=pt['card']['id'],parent=i,leg=k,paid=False,
            arrival=L.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
        yield dict(onset=w['t'],case=case,first=False,history=w['pre']+w['ticks'][:11],
                   prefix=digest_json(pt['actions'][:w['t']+10]))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(V.ROOT/'summary.json')
    assert s['advance']
    pins = _read(V.PLAN)['pins']
    files = [Path(__file__),Path(V.__file__),V.PLAN,V.ROOT/'summary.json',
             V.ROOT/'paired'/'native-audit.json',V.ROOT/'paired'/'summary.json']
    for i,h in enumerate(_read(V.ROOT/'paired'/'summary.json')['files']):
        f = V.path('paired',i)
        assert _hash(f)==h
        files.append(f)
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    cases = [r['case'] for r in samples()]
    assert len(cases)==7
    _write(PLAN,dict(pins=pins,cases=cases,
        method='After TT910, ask for a TT476 teaching attempt from '
        'public high cue +10 on every failed activation. Keep the actual '
        'earlier commands, original public camera and physical partner. '
        'Verify identical approaches, independently reissue through award. '
        'Diagnostic only. Unassisted successes are already recorded.',
        gate='Require at least four repairs on four launches to practice '
        'further high insertion from outcomes. Otherwise distinguish '
        'late-cue and teacher limitations before further training.'))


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
                with (patch.object(P,'family',H.family),S.C.NEAR.local.partner.enabled([]),
                      P.broadened(a),patch.object(S.M.C.core,'draw',P.draw)):
                    z = L.play(r)
                _write(f,dict(protocol=_hash(PLAN),i=i,cpu=process_time()-now,**z))
            z = _read(f)
            assert z['protocol']==_hash(PLAN) and z['case']==r['case']
            assert z['history'][:15]==r['history'][10:] and z['prefix']==r['prefix']
            assert z['replay']['commands']==digest_json(z['tape'])
            records.append(z)
            print(i,z['case']['id'],z['replay']['legal'],round(z['cpu'],1),flush=True)
    starts = sorted({z['case']['id'] for z in records if z['replay']['legal']})
    s = L.T.stats(records)
    ok = len(starts)>=4
    print(s,starts,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=s,starts=starts,
        cpu=sum(z['cpu'] for z in records),files=[_hash(path(i)) for i in range(len(records))],advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
