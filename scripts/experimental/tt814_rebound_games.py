"""Native early-game test of the fixed TT813 rebound movement."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt813_bounce_transfer as B, tt811_fresh_intercept as J
from .tt4_transfer_trial import _read,_write,_hash

L,D = B.L,B.D
ROOT = Path('artifacts/tt814_rebound_games')
PLAN = ROOT/'protocol.json'


class Rebound(B.B.Field):
    def free(self,x):
        if B.descending(x):
            return self.field.predict(B.project(x)[0]/B.B.Q.SCALE).reshape(10,5)
        return super().free(x)


def source(name,i):
    if name=='TT811':
        f = J.ROOT/f'carry-{i:02}.json.gz'
        z = _read(f)
        assert z['complete'] and not z['donor'] and z['protocol']==_hash(J.PLAN)
        return f,z
    with D.context():
        z,g = D.M.resolve(name,i)
        f = D.M.baseline(name,i) if z['donor'] else D.M.path(name,i)
        return f,g


def design():
    assert _read(B.ROOT/'summary.json')['physical']
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (B,L,B.B,B.B.Q,L.O,D,J)]
    files += [Path(__file__),B.PLAN,B.ROOT/'summary.json',D.PLAN,J.PLAN,B.B.BANK]
    cases = []
    for name in (*D.NAMES,'TT811'):
        for i in range(24):
            f,g = source(name,i)
            files.append(f)
            for j,p in enumerate(g['points']):
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    n = k+p['opening_count']
                    if n>=30 or len(w['ticks'])<=6 or not B.descending(w['ticks'][6]['x']):
                        continue
                    arrival = L.A.receipts.arrival(p['events'],p['placements']['delivered'][k])
                    cases.append(dict(panel=name,idx=len(cases),file=str(f),i=i,j=j,k=k,t=w['t'],
                                      leg=k,arrival=arrival,paid=c['legal'],first=n==0,count=n))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},cases=cases,
        method='Triggered shots in first 30 of each historical TT806 and completed '
        'TT811 primary. Reissue the signed prefix with live camera to +6 and substitute '
        'TT766 field with TT813 fixed rebound on descending sightings. Reissue altered '
        'commands through native award. One provisional opening failure in TT811 motivated '
        'the study. Both TT811 and earlier scores are development data here. No edits '
        'to any primary. Prioritize early coverage by design, no trigger in play on '
        'return count or assignment. Separate late-bounce population from low post-bounce.',
        gate='Require >=3 net native repairs, >=1 opening recovered, zero losses, '
        '>=1 save on TT811 before adopting this movement. No fresh credit.'))
    print(len(cases),sum(z['paid'] for z in cases),flush=True)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    return p


def path(c):
    return ROOT/f"shot-{c['idx']:02}.json.gz"


def run(slot):
    p = check()
    L.S.C.worker([slot])
    L.S.M.WORLD[0][0].max_steps = 1000000
    m = Rebound()
    for c in p['cases']:
        f = path(c)
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        with (patch.object(L.S.M.C.core,'draw',L.A.DRAW),L.S.C.NEAR.local.partner.enabled([]),
              patch.object(L,'trigger',B.descending)):
            r = L.live(m,c)
        _write(f,dict(protocol=_hash(PLAN),cpu=process_time()-start,**r))
        print(c['idx'],c['panel'],c['paid'],r['replay']['legal'],flush=True)


def report():
    p = check()
    m = Rebound()
    rows = []
    for c in p['cases']:
        z = _read(path(c))
        assert z['case']==c and z['protocol']==_hash(PLAN)
        assert z['replay']['commands']==L.digest_json(z['tape'])
        move = L.Slow(m)
        h = z['history']
        for j,u in enumerate(z['tape'],6):
            now = h[14+j]
            v = move.command(j,now['x'],np.array(now['q']),np.array(h[13+j]['q']),np.array(now['ref']),m.limits)
            assert v.tolist()==u
        assert move.release==z['release']
        rows.append(dict(c,legal=z['replay']['legal'],cpu=z['cpu'],digest=_hash(path(c))))
    def stats(a):
        return dict(n=len(a),before=sum(v['paid'] for v in a),after=sum(v['legal'] for v in a),
            saves=sum(v['legal'] and not v['paid'] for v in a),
            lost=sum(v['paid'] and not v['legal'] for v in a),
            opening=sum(v['first'] and v['legal'] and not v['paid'] for v in a))
    s = stats(rows)
    panels = {k:stats([v for v in rows if v['panel']==k]) for k in (*D.NAMES,'TT811')}
    ok = s['saves']>=3 and not s['lost'] and s['opening']>=1 and panels['TT811']['saves']>=1
    print(s,panels,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),pooled=s,panels=panels,advance=ok,
                                   rows=rows,cpu=sum(v['cpu'] for v in rows)))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='run':
        run(int(sys.argv[2]))
    else:
        globals()[cmd]()
