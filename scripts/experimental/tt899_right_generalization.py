"""Hold out right practice launches to test real examples against rotated labels."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
from contextlib import contextmanager
import sys
import numpy as np
from . import tt897_native_insertion as X
from .tt4_transfer_trial import _read,_write,_hash

M,R,W,S,H,L = X.B.M,X.R,X.W,X.S,X.H,X.L
ROOT = Path('artifacts/tt899_right_generalization')
PLAN = ROOT/'protocol.json'
ROLES = ('base','paired','rotate')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(X.ROOT/'summary.json')['advance']
    src = Path('artifacts/tt786_fresh_clock/protocol.json')
    deck = _read(src)['deck']
    cases = [dict(card=c,shot=deck['shots'][str(c['id'])]) for c in deck['assessment'][12:]]
    seen = {v['card']['id'] for f in (H.PLAN,R.PLAN) for v in _read(f)['cases']}
    assert len(cases)==12 and seen.isdisjoint(v['card']['id'] for v in cases)
    last = X.B.source(11)
    assert _hash(last)==_read(H.ROOT/'summary.json')['files'][-1]
    state = _read(last)['end']
    assert not state['lessons']
    files = [Path(m.__file__) for m in (X,L,X.B,H,R,M,M.J.C,M.J.T,R.A,W,W.L,W.P)]
    files += [Path(__file__),src,H.PLAN,X.PLAN,last,H.ROOT/'summary.json',X.ROOT/'summary.json']
    pins = _read(X.PLAN)['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,roles=ROLES,cases=cases,start=state,lessons=[],
        method='After TT894 on right practice, play live on last twelve '
        'TT786 assignments, historical with no TT874 or TT894 launch '
        'overlap. TT817 right requests, normal physical fallback. One '
        'point per launch. From same TT894 clock, continue learning time '
        'in all players. Base TT848, add TT893 examples to its regressions '
        'or add with TT896 rotated labels. Read extended movement at '
        'projected x >30 cm on first cue, prior otherwise. Keep the '
        'online timing decision and direct encoder feedback. No TT888 '
        'or TT892 experience. No matched feedback, streak or fresh claims.',
        gate='To pursue the paired model require >=5 additional legal '
        'vs base, net positive after deleting single largest improvement, '
        'more legal on right cues, no lost paid opening, >=99% replies '
        'and both more total and more right wins than rotation. Stop '
        'after twelve. Check per-half and first-change results.'))


class Policy:
    def __init__(self,m,rotate):
        self.base = m.policy
        self.extended = L.extend(m,list(L.lessons(m)),rotate).policy
        self.active = False

    def read(self,j,x):
        if j==0:
            self.active = R.right(x)
        return (self.extended if self.active else self.base).read(j,x)


def motor(role):
    m = R.T.X.M.Motor()
    if role!='base':
        m.policy = Policy(m,role=='rotate')
    m.wing = H.Bank(m)
    return m


def path(role,i):
    return ROOT/f'{role}-{i:02}.json.gz'


@contextmanager
def context():
    with (patch.multiple(M,ROOT=ROOT,PLAN=PLAN,Memory=R.T.U.Memory),
          patch.object(W.L,'family',R.family),patch.object(W,'cue',R.right),M.context()):
        yield


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    return p


def run(role,slot):
    p = check()
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = motor(role)
    with context(),W.P.broadened(a),S.C.NEAR.local.partner.enabled([]):
        mem = M.Memory('trio',p['start'])
        for i,c in enumerate(p['cases']):
            f = path(role,i)
            start = mem.state()
            if f.exists():
                z = _read(f)
                assert z['protocol']==_hash(PLAN) and z['start']==start
                mem = M.Memory('trio',z['end'])
                continue
            now = process_time()
            pt = M.J.T.point(c['card'],c['shot'],0,0,m,mem)
            assert pt['reason']!='timeout'
            test,trace = M.J.verify(dict(points=[pt]),m,M.Memory('trio',start),True)
            assert test.state()==mem.state()
            _write(f,dict(protocol=_hash(PLAN),i=i,role='trio',variant=role,point=pt,trace=trace,
                          start=start,end=mem.state(),cpu=process_time()-now))
            print(role,i,pt['closing_count'],flush=True)


def report():
    p = check()
    stats,points = {},{}
    with context():
        for role in ROLES:
            assert all(_read(path(role,i))['variant']==role for i in range(12))
            with patch.object(M,'path',lambda _,i:path(role,i)):
                s,points[role] = R.A.audit('trio',p,motor(role))
            s['right'],s['paid'] = s.pop('left'),s.pop('left_paid')
            s['halves'] = [sum(s['scores'][k:k+6]) for k in (0,6)]
            stats[role] = s
            print(role,s['scores'],s['total'],s['paid'],s['right'],s['coverage']['reply_rate'])
    diff = {role:R.A.compare(points['paired'],points[role]) for role in ('base','rotate')}
    a,b,c = [stats[k] for k in ROLES]
    d = np.subtract(b['scores'],a['scores'])
    ok = bool(d.sum()>=5 and d.sum()>d.max() and b['paid']>max(a['paid'],c['paid'])
              and not diff['base']['opening_loss'] and b['coverage']['reply_rate']>=.99 and b['total']>c['total'])
    print(ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=stats,first=diff,advance=ok))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(cmd,int(sys.argv[2]))
