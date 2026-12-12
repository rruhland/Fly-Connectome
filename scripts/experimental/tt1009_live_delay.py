"""Historical online play with a causal delay of the current movement on unfamiliar arrivals."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt969_mixed_offset as B, tt988_public_support as H, tt1008_dilation as D
from .tt4_transfer_trial import _read, _write, _hash

Y,G = B.Y,B.G
ROOT = Path('artifacts/tt1009_live_delay')
PLAN = ROOT/'protocol.json'
N = 24


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(B.PLAN)
    s = _read(D.ROOT/'summary.json')
    assert not s['advance'] and len(s['roles'])*len(s['steps'])==20
    assert s['stats']['phase']['legal'][0]==max(max(v['legal']) for v in s['stats'].values())==35
    a = _read(H.ROOT/'summary.json')
    files = [Path(__file__),B.PLAN,B.ROOT/'prior.json',H.PLAN,H.ROOT/'summary.json',
        H.ROOT/'observations.json.gz',D.PLAN,D.ROOT/'summary.json',Path(D.__file__),
        Path(Y.__file__),Path(H.__file__),Path(H.U.Body.__file__)]
    files.extend(B.ROOT/f'prior-{i:02}.json.gz' for i in range(N))
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(indices=list(range(N)),roles=['delay'],cutoff=a['report']['6-6']['standard']['cutoff'],
        method='Post hoc historical TT969. Of 20 TT1008 timing transformations on this '
            'same roster the best single fixed delay scored 35/53, saving six native '
            'faults and spoiling one win. No representation reached the separate gate '
            'for learning a speed selector. Test that fixed change alone live. At +6 '
            'if TT988 camera distance exceeds the established cutoff, interpolate '
            'the current and past observed feedback drives 20 percent more slowly '
            'to at most 1.5 controls late. Recompute each of those drives from the '
            'live policy and actual body at that control. The original online learning '
            'is active throughout. Native TT817 opponent with TT969 assigned deck, '
            'original carried state and no limits before an arm failure. Reconstruct '
            'every command and memory update from public data. No enrollment claim.',
        gate='For further evaluation require >=2 net saves at first matched delay, '
            'no new immediate loss, higher total and median, and >=99% partner replies. '
            'Report any carry-mediated earlier differences separately.')
    _write(PLAN,p)


class Delay:
    """Convert a stream of undelayed controller outputs into delayed drive commands."""
    def __init__(self):
        self.history = []

    def step(self,u,feedback):
        k = len(self.history)
        self.history.append(u[:5]+feedback)
        if k==0:
            return u
        at = k-min(1.5,.20*(k+.5))
        i = int(at)
        a,b = self.history[i:i+2]
        target = a+(at-i)*(b-a)
        v = u.copy()
        v[:5] = np.clip(target-feedback,-.8,.8)
        return v


class Select(Y.Select):
    delay = None

    def step(self,j,x,q,prev,ref,limits):
        u = super().step(j,x,q,prev,ref,limits)
        if j==6:
            v = H.U.H.view(x)
            if v is not None:
                key = v/H.U.R.SCALE[:6]
                if self.m.standard.query(key,k=5)[0][-1]>self.m.cutoff:
                    self.delay = Delay()
        if self.delay is not None:
            feedback = self.m.actor.gain@H.U.Body.body(q,prev,ref)
            u = self.delay.step(u,feedback)
            if self.choice:
                self.choice['delayed'] = True
        return u


def motor(role):
    m = Y.motor('early')
    obs = _read(H.ROOT/'observations.json.gz')
    m.standard = cKDTree([r['6'][:6] for r in obs['base']])
    m.cutoff = _read(PLAN)['cutoff']
    return m


@contextmanager
def course(a):
    with Y.course(a),patch.object(Y.J.C,'Motion',Select),patch.object(Y.J.G,'Movement',Select):
        yield


def run(slot):
    with patch.multiple(G,ROOT=ROOT,PLAN=PLAN,ROLES=('delay',),INDICES=list(range(N)),
                        motor=motor,context=course):
        G.run('delay',slot)


def report():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    old,new = _read(B.ROOT/'prior.json'),_read(ROOT/'delay.json')
    changes = []
    delayed = 0
    for i in range(N):
        f,g = B.ROOT/f'prior-{i:02}.json.gz',ROOT/f'delay-{i:02}.json.gz'
        assert old['files'][i]==_hash(f) and new['files'][i]==_hash(g)
        a,b = _read(f),_read(g)
        delayed += sum(bool((c['eligibility'] or {}).get('delayed')) for pt in b['points'] for c in pt['credit'])
        for j,(u,v) in enumerate(zip(a['points'],b['points'])):
            assert u['card']==v['card']
            t = next((t for t,(x,y) in enumerate(zip(u['actions'],v['actions'])) if x!=y),None)
            if t is None:
                assert u['actions']==v['actions']
                continue
            k = max(k for k,w in enumerate(u['windows']) if w['t']<=t)
            x,y = [pt['windows'][k] for pt in (u,v)]
            step = t-x['t']
            assert x['t']==y['t'] and x['ticks'][:step+1]==y['ticks'][:step+1]
            arrival = B.V.A.J.K.B.W.A.receipts.arrival
            shots = [arrival(pt['events'],pt['placements']['delivered'][k]) for pt in (u,v)]
            assert shots[0]==shots[1]
            direct = bool((v['credit'][k]['eligibility'] or {}).get('delayed')) and step>=7
            changes.append(dict(i=i,j=j,k=k,step=step,direct=direct,
                                paid=[pt['credit'][k]['legal'] for pt in (u,v)]))
            break
    net = sum(v['paid'][1]-v['paid'][0] for v in changes if v['direct'])
    other = sum(v['paid'][1]-v['paid'][0] for v in changes if not v['direct'])
    a,b = old['stats'],new['stats']
    lost = sum(x>0 and y==0 for x,y in zip(a['scores'],b['scores'],strict=True))
    rate = new['coverage']['reply_rate']
    ok = net>=2 and not lost and b['median']>a['median'] and b['total']>a['total'] and rate>=.99
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),report=_hash(ROOT/'delay.json'),
        changes=changes,delayed=delayed,net=net,indirect=other,lost=lost,
        prior=a,stats=b,replies=rate,advance=ok))
    print(a,b,net,other,lost,rate,ok)


if __name__=='__main__':
    run(int(sys.argv[2])) if sys.argv[1]=='run' else globals()[sys.argv[1]]()
