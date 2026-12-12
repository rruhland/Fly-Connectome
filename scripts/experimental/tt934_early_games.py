"""Prospective developmental transfer of the high feedback stroke to mixed games."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt931_high_retention as L,tt919_combined_skills as G
from .tt4_transfer_trial import _read,_write,_hash

E,J,P,F = G.E,G.E.J,G.P,L.F
ROOT = Path('artifacts/tt934_early_games')
PLAN = ROOT/'protocol.json'
ROLES = ('paired','early')
INDICES = list(range(12,24))
base_motor,base_context,base_verify = G.motor,G.context,E.verify


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(G.PLAN)
    study = _read(L.ROOT/'summary.json')
    assert study['stats']['advance']
    old = Path('artifacts/tt786_fresh_clock/protocol.json')
    deck = _read(old)['deck']
    ids = {deck['assessment'][i]['id'] for i in INDICES}
    assert len(ids)==12
    assert ids.isdisjoint(r['id'] for r in _read(L.PLAN)['jobs'])
    assert ids.isdisjoint(r['id'] for r in _read(L.U.PLAN)['cases'])
    assert ids.isdisjoint(r['case']['id'] for r in _read(F.PLAN)['cases'])
    files = [Path(m.__file__) for m in (L,F,G,J.T,J.G,J.C,E.M)]
    files += [Path(__file__),G.PLAN,G.ROOT/'summary.json',L.PLAN,L.ROOT/'summary.json',old]
    pins = _read(L.PLAN)['pins']
    pins.update(p['pins'])
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,deck=deck,start=p['start'],roles=ROLES,indices=INDICES,
        method='TT919 combined player in both arms on TT786 second half '
        'historical launches. TT817 continuously drawn mixed requests '
        'and physical fallback, complete streaks, through actual arm '
        'failure. Early only, use TT929 energy from past camera packets '
        'to activate TT930 on tick six even if a specialist initiated '
        'the approach. Update timing, suppress assigning awards to '
        'interrupted skill choices. Reconstruct every active command, '
        'timing, route and memory from the same public histories. '
        'All seven TT930 and nine TT904 teaching launches excluded. '
        'No TT905 training, no qualification claim.',
        gate='Require >=2 net first matched saves without lost opening, '
        'at least 5 additional total, no median decrease and >=99% '
        'replies for retained skill. If fewer than three different '
        'first interventions report limited evidence. For wider '
        'advancement require median >=10, high and both lateral contacts.'))


class Player(J.G.Player):
    def command(self,x,q,ref,stride,lo,hi):
        self.model.pre = self.history
        return super().command(x,q,ref,stride,lo,hi)


class Select(G.Select):
    def step(self,j,x,q,prev,ref,limits):
        m = self.m
        if j==0:
            pre = list(m.pre) if m.recheck is None else next(m.recheck)
            self.energy = F.Z.aperture(dict(pre=pre,ticks=[dict(x=x)]))
        if j<6 or self.energy<1.25 or not m.early:
            return super().step(j,x,q,prev,ref,limits)
        if j==6:
            self.stroke = L.U.R.G.Slow(m.early)
            if x is not None and x[4]<-.85:
                pred,use = self.mem.predict(x)
                self.clock = dict(x=list(x),pred=pred,use=use,target=None)
        if self.clock and self.clock['target'] is None:
            y = J.C.H.target(j,x)
            if y is not None:
                self.clock['target'] = float(y)
        u = self.stroke.command(j,x,q,prev,ref,limits)
        self.choice = dict(early=self.energy,slow=True,release=self.stroke.release,clock=self.clock)
        return u


def motor(role):
    m = base_motor('combined')
    m.early = m.recheck = None
    if role=='early':
        examples = list(F.lessons(m.extra,_read(F.PLAN)['cases']))
        m.early,ids = L.U.augment(m.extra,examples,None,False)
        assert len(ids)==7 and m.early.extra is None
    return m


def verify(g,m,mem,live):
    m.recheck = iter(w['pre'] for pt in g['points'] for w in pt['windows'])
    try:
        result = base_verify(g,m,mem,live)
        assert next(m.recheck,None) is None
        return result
    finally:
        m.recheck = None


@contextmanager
def course(a):
    with (base_context(a),patch.object(J.T,'Player',Player),patch.object(J.C,'Motion',Select),
          patch.object(J.G,'Movement',Select),patch.object(E,'verify',verify)):
        yield


@contextmanager
def context():
    with patch.multiple(G,ROOT=ROOT,PLAN=PLAN,ROLES=ROLES,INDICES=INDICES,motor=motor,context=course):
        yield


def report():
    G.check()
    changes,early = [],[]
    s = [_read(ROOT/f'{role}.json') for role in ROLES]
    for j,i in enumerate(INDICES):
        a,b = [G.path(role,i) for role in ROLES]
        assert [_hash(a),_hash(b)]==[z['files'][j] for z in s]
        g = _read(b)
        v = G.C.A.first(g,_read(a))
        if v:
            assert v['offset']>=6
            changes.append(v)
        for l,pt in enumerate(g['points']):
            G.check_families(g)
            for k,c in enumerate(pt['credit']):
                if (c['eligibility'] or {}).get('early'):
                    assert F.Z.aperture(pt['windows'][k])==c['eligibility']['early']
                    early.append([i,l,k,c['legal']])
    net = sum(int(v['legal'][0])-int(v['legal'][1]) for v in changes if v['matched'])
    lost = sum(v['j']==v['k']==0 and v['legal']==[False,True] for v in changes)
    a,b = [z['stats'] for z in s]
    c = s[1]['coverage']
    ok = (net>=2 and not lost and b['total']>=a['total']+5 and b['median']>=a['median']
          and c['reply_rate']>=.99 and len(changes)>=3)
    broad = ok and b['median']>=10 and all(c['actual'][k]['touches'] for k in ('high','left','right'))
    print(a,b,net,lost,c['actual'],c['reply_rate'],ok,broad)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),changes=changes,net=net,lost=lost,early=early,
       reports={role:_hash(ROOT/f'{role}.json') for role in ROLES},transfer=bool(ok),advance=bool(broad)))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        with context():
            report() if cmd=='report' else G.run(cmd,int(sys.argv[2]))
