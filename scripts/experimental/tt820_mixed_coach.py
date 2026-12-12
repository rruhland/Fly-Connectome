"""Acquire teacher movements on the expanded left side of TT817."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt765_slow_teacher as T, tt817_mixed_practice as P
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

ROOT = Path('artifacts/tt820_mixed_coach')
PLAN = ROOT/'protocol.json'


def material():
    rows = []
    for i in range(12):
        f = P.record_path(i)
        p = _read(f)['point']
        for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
            x = w['ticks'][10]['x']
            X = x[0]+x[3]*(-1.53-x[1])/x[4]
            if X>=-.30:
                continue
            case = dict(origin=str(f),point=0,parent=i,leg=k,paid=c['legal'],projected=X,
                arrival=T.A.receipts.arrival(p['events'],p['placements']['delivered'][k]))
            rows.append(dict(onset=w['t'],case=case,first=k==0,history=w['pre']+w['ticks'][:11],
                             prefix=digest_json(p['actions'][:w['t']+10])))
    return rows


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (P,T,T.O,T.C,T.C.mentor)]
    files += [Path(__file__),P.PLAN,P.ROOT/'summary.json',P.ROOT/'native-audit.json',
              T.C.mentor.PLAN,T.C.mentor.BANK,*[P.record_path(i) for i in range(12)]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cases=[r['case'] for r in material()],method='Mixed TT817 actual receipts. '
        'All left of -30 cm at y=-1.53 using public cue +10. The left tail '
        'was seen to contain seven mistakes. Include all successes there as well. '
        'Restore the signed prefix and take over on the first cue with the frozen '
        'ordinary TT476 teacher. Arm sees public inputs. Match arrival and independently '
        'reissue suffix. Teacher selection given foreknowledge of membership, for '
        'coaching diagnosis only. No samples enter the primary.',
        gate='Require four or more rescued left faults and no more than one lost '
        'win for collecting broader practice lessons from this teacher. Otherwise '
        'seek independent movement acquisition.'))


def path(i):
    return ROOT/f'example-{i:02}.json.gz'


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    rows = material()
    assert p['cases']==[r['case'] for r in rows]
    S = T.S
    with S.C.speed.fast_court():
        T.C.mentor.worker([0],'teacher')
        a = S.M.WORLD[0][0]
        with (S.C.NEAR.local.partner.enabled([]),P.broadened(a),
              patch.object(S.M.C.core,'draw',P.draw)):
            for i,r in enumerate(rows):
                f = path(i)
                if f.exists():
                    assert _read(f)['protocol']==_hash(PLAN)
                    continue
                start = process_time()
                def source(f):
                    if str(f)==r['case']['origin']:
                        return dict(points=[_read(f)['point']])
                    return _read(f)
                with patch.object(T,'_read',source):
                    result = T.play(r)
                _write(f,dict(protocol=_hash(PLAN),i=i,cpu=process_time()-start,**result))
                print(i,r['case']['paid'],result['replay']['legal'],flush=True)
    records = [_read(path(i)) for i in range(len(rows))]
    for z,r in zip(records,rows,strict=True):
        assert z['case']==r['case'] and z['history'][:15]==r['history'][:15]
        assert z['replay']['commands']==digest_json(z['tape'])
    s = T.stats(records)
    print(s)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=s,cpu=sum(z['cpu'] for z in records),
        files=[_hash(path(i)) for i in range(len(records))],advance=s['save']>=4 and s['loss']<=1))


if __name__=='__main__':
    globals()[sys.argv[1]]()
