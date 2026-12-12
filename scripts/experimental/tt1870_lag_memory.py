"""Recoverable posture lag conditional on a successful optical flight."""
from pathlib import Path
import sys
import numpy as np

from .tt4_transfer_trial import _read, _write, _hash
from . import tt1405_mixed_budget as B

ROOT = Path('artifacts/tt1870_lag_memory')
BANK = ROOT/'wins.npz'
PLAN = ROOT/'protocol.json'
ROLES = ['prior','lag','reverse','shuffled','elbow','posture','velocity','blend']


def key(ticks):
    x,y,z,vx,vy,vz = ticks[6]['x']
    t = (-1.53-y)/min(-.5,vy)
    h = (vz+np.sqrt(max(0.,vz*vz+19.62*(z-.78))))/9.81
    projected = x+vx*t
    if vz<0 and h<t:
        h = max(h,0.)
        t = (t-h)/.88
        vz,z = .87*(9.81*h-vz),.78
    q,prev,ref = [np.array(z[:5]) for z in (ticks[6]['q'],ticks[5]['q'],ticks[6]['ref'])]
    flight = np.array([projected,z+vz*t-4.905*t*t,t,vx,vy,vz-9.81*t])
    return flight/[.08,.07,.045,.9,.75,.8],q,ref-q,q-prev


def build():
    ROOT.mkdir(exist_ok=True)
    parent = ROOT.parent/'tt905_confirmation'
    src = ROOT.parent/'tt1741_servo_practice'
    target = _read(src/'summary.json')['rows']
    ids = {r['launch'] for r in target}
    from .tt1155_practice_archive import finger
    release = {r['release'] for r in target}
    pins = {str(f):_hash(f) for f in (Path(__file__).relative_to(Path.cwd()),
            src/'summary.json',src/'protocol.json',parent/'audit-carry.json')}
    rows = []
    for i,h in enumerate(_read(parent/'audit-carry.json')['result']['files']):
        f = parent/f'carry-{i:02}.json.gz'
        assert _hash(f)==h
        pins[str(f)] = h
        for pt in _read(f)['points']:
            if pt['card']['id'] in ids or finger(pt['shot']) in release:
                continue
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                t = w['ticks']
                if not k or not c['legal'] or len(t)<7 or not t[0]['x'] or not t[6]['x'] or t[6]['x'][4]>=-.85:
                    continue
                rows.append((*key(t),B.family(t[0]['x'])!='other'))
    np.savez_compressed(BANK,**dict(zip(('key','q','lag','velocity','wing'),map(np.array,zip(*rows)))))
    _write(PLAN,dict(pins=pins,bank=_hash(BANK),count=len(rows),wings=sum(r[-1] for r in rows),
        roles=ROLES,method='Compare the attained joint reference lag at +6 with that in eight nearest '
        'successful TT905 follow-ups by projected camera cue. Correct excess lag during the next three '
        'controls with bounded rate changes. Controls reverse and shuffle. Other probes isolate elbow, '
        'posture, velocity and a blend of all three signals. TT1741 archived optical practice only. '
        'Compare 46 earlier and 39 later, including all baseline collisions and awards.',
        gate='Seek two net later saves, at most one loss, beating reverse and shuffled for lag.'))
    print(len(rows),sum(r[-1] for r in rows))


def edit(ticks,bank,stride):
    x,q,lag,velocity = key(ticks)
    dist = np.linalg.norm(bank['key']-x,axis=1)
    idx = np.argsort(dist,kind='stable')[:8]
    def mean(k):
        return bank[k][idx].mean(axis=0)
    a = mean('lag')-lag
    b = mean('q')-q
    c = mean('velocity')-velocity
    random = bank['lag'][bank['shuffle'][idx]].mean(axis=0)-lag
    changes = np.zeros((len(ROLES),32,5))
    change = np.array([a,-a,random,a*[0,0,1,0,0],b,2*c,(a+b+2*c)/2])
    changes[1:,:3] = np.clip(change/(3*stride),-.25,.25)[:,None,:]
    return changes,dict(distance=float(dist[idx[0]]),wings=int(bank['wing'][idx].sum()),
                        error=a.tolist(),velocity=c.tolist(),pose=b.tolist())


def run(slot):
    from . import tt1741_servo_practice as S
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    assert p['bank']==_hash(BANK)
    for plan in (S.T.T.PLAN,S.R.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(plan)['pins'].items())
    with np.load(BANK) as data:
        bank = dict(data)
    bank['shuffle'] = np.random.default_rng(1870).permutation(len(bank['key']))
    P = S.P
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    ref = _read(S.ROOT/'summary.json')['rows']
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for item in S.items(m):
            r,pt,w,c,l = item
            if B.family(w['ticks'][0]['x'])=='other':
                continue
            source = ref[len(rows)]
            assert source['prefix']==r['prefix']
            changes,note = edit(w['ticks'][:7],bank,m.limits[0,:5])
            z,h,_ = S.R.measure(a,sim,m,item,changes)
            if r['touched']:
                check = S.R.check(pt,source['leg'],z,h,0)
                assert max(check['exit'],check['joints'])<1.e-7
            rows.append(dict(prefix=r['prefix'],panel=source['panel'],legal=z['legal'].tolist(),**note))
            if len(rows)%10==0:
                print(len(rows),flush=True)
    y = np.array([r['legal'] for r in rows])
    assert y.shape==(85,len(ROLES))
    test = S.stats(y[46:])
    wins = test['legal']
    passed = wins[1]>=wins[0]+2 and test['lost'][1]<=1 and wins[1]>max(wins[2:4])
    s = dict(earlier=S.stats(y[:46]),later=test,passed=passed)
    print(s)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,**s))


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    globals()[sys.argv[1]](*sys.argv[2:])
