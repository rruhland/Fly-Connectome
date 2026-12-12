"""Can a small set of right-side examples teach the missing movement?"""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt874_right_transfer as R, tt875_wide_faults as L
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

W,T,S,P = R.W,L.T,L.S,L.P
ROOT = Path('artifacts/tt893_right_coach')
PLAN = ROOT/'protocol.json'


def source(i):
    return R.ROOT/f'trio-{i:02}.json.gz'


def path(i):
    return ROOT/f'example-{i:02}.json.gz'


def material():
    rows = []
    for i in range(12):
        f = source(i)
        pt = _read(f)['point']
        for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
            x = w['ticks'][0]['x']
            if not R.right(x):
                continue
            case = dict(origin=str(f),point=0,parent=i,leg=k,paid=c['legal'],
                projected=W.L.projection(x),
                arrival=T.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
            rows.append(dict(onset=w['t'],case=case,first=k==0,history=w['pre']+w['ticks'][:11],
                             prefix=digest_json(pt['actions'][:w['t']+10])))
    wins = [r for r in rows if r['case']['paid']]
    faults = [r for r in rows if not r['case']['paid']]
    assert len(faults)==8 and len(wins)==21
    def key(row):
        return W.key(row['history'][14]['x'])
    for r in faults:
        nearest = min(wins,key=lambda v:np.linalg.norm(key(r)-key(v)))
        wins.remove(nearest)
        yield r
        yield nearest


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (R,L,P,T,T.O,T.C,T.C.mentor,W)]
    files += [Path(__file__),R.PLAN,R.ROOT/'summary.json',T.C.mentor.PLAN,T.C.mentor.BANK]
    for i,digest in enumerate(_read(R.ROOT/'summary.json')['results']['trio']['files']):
        assert _hash(source(i))==digest
        files.append(source(i))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cases=[r['case'] for r in material()],
        method='After poor mirror transfer TT874 and failed contact transfer '
        'TT890, ask whether a small amount of right experience can teach a '
        'native right movement. Use all eight TT874 trio right cue failures '
        'in order paired greedily to a distinct paid cue with smallest '
        'distance in public TT822 projected camera coordinates. On each '
        'original arrival restore native prefix and give the TT476 coach '
        'the public inputs at onset. Verify the award by tape reissue. '
        'Hindsight selection is for training only. No change to fresh play.',
        gate='For right practice require >=4 rescues among eight faults, '
        '<=2 lost wins, at least eight successful examples. Otherwise stop '
        'this training source. Test movement and transfer of left competence '
        'separately on different historical launches.'))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    rows = list(material())
    assert p['cases']==[v['case'] for v in rows]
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
                with (patch.object(T,'_read',read),patch.object(P,'family',R.family),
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
    ok = s['save']>=4 and s['loss']<=2 and sum(v['replay']['legal'] for v in records)>=8
    print(s,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=s,cpu=sum(z['cpu'] for z in records),
        files=[_hash(path(i)) for i in range(len(records))],advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
