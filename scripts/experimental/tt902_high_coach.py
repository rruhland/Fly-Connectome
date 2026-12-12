"""Is a teacher movement available on actually earned high flights?"""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt900_high_exposure as H, tt893_right_coach as R
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

P,T,S = H.P,R.T,H.S
ROOT = Path('artifacts/tt902_high_coach')
PLAN = ROOT/'protocol.json'
FAMILIES = [P.family,H.family]


def material():
    for n,folder in enumerate((P.ROOT,H.ROOT)):
        p = _read(folder/'protocol.json')
        audit = _read(folder/'native-audit.json')
        for r in audit['high_patch']:
            i, = [i for i,v in enumerate(p['cases']) if v['card']['id']==r['id']]
            f = folder/f'point-{i:02}.json.gz'
            assert _hash(f)==_read(folder/f'replay-{i:02}.json.gz')['pins']['source']
            pt = _read(f)['point']
            k = r['leg']
            w = pt['windows'][k]
            c = pt['credit'][k]
            assert k>0 and c['legal']==r['legal']
            case = dict(origin=str(f),point=0,parent=i,leg=k,paid=c['legal'],group=n,
                arrival=T.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
            yield dict(onset=w['t'],case=case,first=False,history=w['pre']+w['ticks'][:11],
                       prefix=digest_json(pt['actions'][:w['t']+10]))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists() and _read(H.ROOT/'result.json')['advance']
    rows = list(material())
    assert len(rows)==6 and sum(r['case']['paid'] for r in rows)==2
    files = [Path(m.__file__) for m in (P,H,R,T,T.O,T.C,T.C.mentor,H.A)]
    files += [Path(__file__),H.PLAN,P.PLAN,H.ROOT/'result.json',T.C.mentor.PLAN,T.C.mentor.BANK]
    for r in rows:
        v = r['case']
        f = Path(v['origin'])
        files += [f,f.parent/f"replay-{v['parent']:02}.json.gz",f.parent/'native-audit.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cases=[r['case'] for r in rows],
        method='Each earned TT817 and TT900 high crossing witnessed on '
        'the actual player path. Recreate the signed approach with its '
        'original physical partner and start TT476 teacher at the public '
        'cue. The teacher acts only on optical and body observations. '
        'Verify each high delivery hash and tape. This selection requires '
        'hindsight and cannot identify high shots in deployment.',
        gate='Require at least three saves on at least two different starts '
        'and no lost wins before training a high skill with this teacher. '
        'Treat repeated launches as correlated. No threshold sweep.'))


def path(i):
    return ROOT/f'example-{i:02}.json.gz'


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    rows = list(material())
    assert p['cases']==[r['case'] for r in rows]
    records = []
    with S.C.speed.fast_court():
        T.C.mentor.worker([3],'teacher')
        a = S.M.WORLD[0][0]
        for i,r in enumerate(rows):
            f = path(i)
            if not f.exists():
                def read(g):
                    if str(g)==r['case']['origin']:
                        return dict(points=[_read(g)['point']])
                    return _read(g)
                now = process_time()
                with (patch.object(T,'_read',read),patch.object(P,'family',FAMILIES[r['case']['group']]),
                      S.C.NEAR.local.partner.enabled([]),P.broadened(a),
                      patch.object(S.M.C.core,'draw',P.draw)):
                    z = T.play(r)
                _write(f,dict(protocol=_hash(PLAN),i=i,cpu=process_time()-now,**z))
            z = _read(f)
            assert z['protocol']==_hash(PLAN) and z['case']==r['case']
            assert z['history'][:15]==r['history'][:15]
            assert z['replay']['commands']==digest_json(z['tape'])
            records.append(z)
            print(i,r['case']['paid'],z['replay']['legal'],round(z['cpu'],1),flush=True)
    s = T.stats(records)
    starts = {z['case']['origin'] for z in records if not z['case']['paid'] and z['replay']['legal']}
    ok = s['save']>=3 and s['loss']==0 and len(starts)>=2
    print(s,len(starts),ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=s,starts=len(starts),
        cpu=sum(z['cpu'] for z in records),files=[_hash(path(i)) for i in range(len(records))],advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
