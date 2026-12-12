"""Retain online timing and left competence while adding right and high skills."""
from contextlib import contextmanager
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch
import sys
from . import tt908_right_learning as R, tt910_high_transfer as H
from .tt4_transfer_trial import _read,_write,_hash

Z,E,S,P = H.H.G,H.E,H.S,H.P
C,M = H.H.F,E.M
ROOT = Path('artifacts/tt917_combined_skills')
PLAN = ROOT/'protocol.json'
ROLES = ('prior','combined')
INDICES = list(range(12,24))
CHOOSE = M.Memory.choose


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert all(_read(m.ROOT/'summary.json')['advance'] for m in (R,H))
    last = R.ROOT/'carry-11.json.gz'
    assert _hash(last)==_read(R.ROOT/'summary.json')['results']['carry']['files'][-1]
    start = dict(_read(C.LAST)['end'],right=_read(last)['end']['lessons'])
    assert len(start['right'])==126 and len(start['lessons'])==187
    files = [Path(m.__file__) for m in (E,M,Z,C,R,H,H.U.R.G,E.U,M.J.C,C.A)]
    files += [Path(__file__),last,C.LAST,R.PLAN,H.PLAN,Z.PLAN,E.PLAN,
              R.ROOT/'summary.json',H.ROOT/'summary.json']
    pins = {}
    for m in (H,R,E):
        pins.update(_read(m.PLAN)['pins'])
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,deck=_read(Z.PLAN)['deck'],indices=INDICES,start=start,roles=ROLES,
        method='Last 12 historical TT783 starts outside TT873 and TT909. '
        'Use TT817 rotating broad requests and ordinary fallback throughout. '
        'Live full games through actual fault. Start both with TT872 timing '
        'and left outcomes. Prior retains TT848 and TT859. Combined adds '
        'right choice and expanded TT848 from TT908 with its carried right '
        'awards plus TT910 high movement only on public slow high cues. '
        'Track every decision including slow switches. Continue credit '
        'from actual outcomes. No TT892 or TT905 experience. Historical '
        'assignment overlaps with earlier practice. No qualification credit.',
        gate='Seek >=2 net first matched saves, >=10 extra legal, median '
        'gain, no opening lost and >=99% replies. For larger trial also '
        'require median >=10 and at least one actual high and both wide '
        'contact zones. Report realized exposures independently.'))


class Memory(E.Memory):
    def __init__(self,role,state):
        super().__init__(role,state)
        self.right = list(state['right'])

    def state(self):
        return dict(super().state(),right=self.right.copy())

    def choose_right(self,x):
        return CHOOSE(SimpleNamespace(lessons=self.right,role='carry'),E.W.key(x))

    def update(self,e,legal):
        if e and e.get('right'):
            r = e['right']
            self.right.append([r['key'],int(r['use']),int(legal)])
        super().update(e,legal)


class Select(M.Select):
    def step(self,j,x,q,prev,ref,limits):
        if j==0:
            self.right = self.mem.choose_right(x) if self.m.combined and R.R.right(x) else None
            if self.m.combined:
                self.m.policy.active = bool(self.right and self.right['use'])
            self.high = False
        if j==10 and self.m.combined and self.slow and H.U.L.high(x):
            self.high = True
        u = super().step(j,x,q,prev,ref,limits)
        if self.choice:
            if self.right:
                self.choice['right'] = self.right
            if self.high:
                self.choice['high'] = True
        return u


def motor(role):
    m = E.motor('carry')
    m.combined = role=='combined'
    m.extra = None
    if m.combined:
        m.policy = R.Policy(m,False)
        m.extra = H.motor('paired').extra
    return m


@contextmanager
def context(a):
    with (patch.object(E,'Memory',Memory),patch.object(M,'Select',Select),E.context('carry'),
          patch.object(H.U.R.G,'Slow',H.Slow),P.broadened(a),patch.object(S.M.C.core,'draw',P.draw)):
        yield


def path(role,i):
    return ROOT/f'{role}-{i:02}.json.gz'


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    return p


def run(role,slot):
    assert role in ROLES
    p = check()
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = motor(role)
    state = p['start']
    files,points,scores = [],[],[]
    cpu = 0.
    with context(a):
        for i in INDICES:
            f = path(role,i)
            t = process_time()
            if f.exists():
                g = _read(f)
                assert g['protocol']==_hash(PLAN) and g['start']==state
            else:
                g = E.J.F.X.native(i,p['deck'],m,Memory('carry',state))
                g.update(protocol=_hash(PLAN),role=role)
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            assert S.match.verify_stream(g,p['deck'],i)==g['returns']
            clone,trace = E.verify(g,m,Memory('carry',state),True)
            state = clone.state()
            assert state==g['end']
            if f.exists():
                assert trace==g['trace']
            else:
                g.update(trace=trace,cpu=process_time()-t)
                E.write(f,g)
            points.extend((i,q,True) for q in g['points'])
            files.append(_hash(f))
            scores.append(g['returns'])
            cpu += g['cpu']
            print(role,i,g['returns'],state['n'],len(state['right']),round(cpu,1),flush=True)
        coverage = P.summarize(points,P.coverage.calibration())
    assert coverage['legal']==sum(scores)
    _write(ROOT/f'{role}.json',dict(protocol=_hash(PLAN),files=files,stats=E.X.M.stats(scores),
          cpu=cpu,coverage=coverage))


def report():
    check()
    changes = []
    s = [_read(ROOT/f'{role}.json') for role in ROLES]
    for j,i in enumerate(INDICES):
        a,b = [path(role,i) for role in ROLES]
        assert [_hash(a),_hash(b)]==[z['files'][j] for z in s]
        v = C.A.first(_read(b),_read(a))
        if v:
            changes.append(v)
    net = sum(int(v['legal'][0])-int(v['legal'][1]) for v in changes if v['matched'])
    lost = sum(v['j']==v['k']==0 and v['legal']==[False,True] for v in changes)
    a,b = [z['stats'] for z in s]
    c = s[1]['coverage']
    ok = (net>=2 and not lost and b['total']>=a['total']+10 and b['median']>a['median']
          and c['reply_rate']>=.99)
    broad = ok and b['median']>=10 and all(c['actual'][k]['touches'] for k in ('high','left','right'))
    print(a,b,net,lost,c['actual'],c['reply_rate'],ok,broad)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),changes=changes,net=net,lost=lost,
       reports={role:_hash(ROOT/f'{role}.json') for role in ROLES},transfer=bool(ok),advance=bool(broad)))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(cmd,int(sys.argv[2]))
