"""Return earlier skill competence records before online extended practice."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt826_prior_recall as E, tt823_audit as A
from .tt4_transfer_trial import _read,_write,_hash

M,W = E.M,E.W
ROOT = Path('artifacts/tt827_lifetime_play')
PLAN = ROOT/'protocol.json'
ROLES = ('carry','locked','wins','mistakes')
Clock = M.Memory


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(E.ROOT/'summary.json')
    assert s['advance']
    p = M.check()
    src = _read(E.PLAN)['sources'][:3]
    bank = sum((E.earlier(g) for g in src),[])
    files = [Path(m.__file__) for m in (A,M,E,W)]
    files += [Path(__file__),M.PLAN,E.PLAN,M.ROOT/'summary.json',E.ROOT/'summary.json',
             *[Path(f) for f in sum(src,[])]]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(roles=ROLES,lessons=bank+p['lessons'],old_size=len(bank),
        design='TT823 native left course repeated, preserving clock initial state and '
        'continuous timing updates in all arms. Prepend public competence outcomes '
        'from TT806 TT775/783/786. Keep TT811 out of competence initialization. '
        'Locked freezes selector. Wins and mistakes restrict only competence data '
        'in old and extended experience. Same prior and direct movements, no other '
        'change. Historical results through TT826 inspected. No qualifying claims.',
        gate='Carry above TT821 in median and total, >=.98 powered answers, zero '
        'additional opening faults. For practice benefit require above TT823 cold '
        'in first half, above locked in total and >= TT823 carry. Require more legal '
        'than both one-sided rules for two-sided benefit. Test retention of actual '
        'final selector separately on TT825 TT811 and on older skills.')
    _write(PLAN,p)
    print(len(bank),flush=True)


def allow(role,y):
    return not (role=='wins' and not y or role=='mistakes' and y)


class Memory(Clock):
    def update(self,e,legal):
        role = self.role
        if role in ('wins','mistakes'):
            self.role = 'carry' if allow(role,legal) else 'locked'
        try:
            super().update(e,legal)
        finally:
            self.role = role


def initial(p,role):
    return Memory(role,dict(p['start'],lessons=[v for v in p['lessons'] if allow(role,v[2])]))


def report():
    p = M.check()
    m = M.J.D.Motor()
    m.wing = W.Wing(m)
    with M.context():
        data = {k:A.audit(k,p,m) for k in ('base',*ROLES)}
    s = {k:v[0] for k,v in data.items()}
    paired = {k:A.compare(data[k][1],data['base'][1]) for k in ROLES}
    earlier = _read(Path('artifacts/tt823_competence/summary.json'))['results']
    a,b = s['carry'],s['base']
    transfer = (a['median']>b['median'] and a['total']>b['total'] and a['coverage']['reply_rate']>=.98
                and not paired['carry']['opening_loss'])
    online = (transfer and a['first']>earlier['cold']['first'] and a['total']>s['locked']['total']
              and a['total']>=earlier['carry']['total'])
    credit = a['total']>max(s[k]['total'] for k in ('wins','mistakes'))
    for k,r in s.items():
        print(k,r['total'],r['median'],r['first'],r['left_paid'],r['left'],r['coverage']['answered'])
    print(transfer,online,credit)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=s,paired=paired,
                                   transfer=transfer,online=online,credit=credit))


if __name__=='__main__':
    arg = sys.argv[1]
    if arg=='design':
        design()
    else:
        with patch.multiple(M,ROOT=ROOT,PLAN=PLAN,ROLES=ROLES,Memory=Memory,initial=initial):
            report() if arg=='report' else M.run(arg)
