"""Check rewards, memories, joint commands, matched benefits and rally breadth."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1952_live_lessons as L, tt1604_credit_audit as J
from . import tt1820_rapid_failures as A
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1953_lesson_audit')


class Check:
    """Reconstruct the conditional score using a Cholesky factor and actual rewards."""
    def __init__(self,mode='online'):
        self.mode = mode
        with np.load(L.BANK) as bank:
            self.bank = dict(bank)
        y = self.bank['y']
        mask = y.any(1) if mode!='cold' else np.zeros(len(y),bool)
        y = y[mask].astype(float)
        self.x = self.bank['x'][mask]
        self.base = (y.sum(0)+.5)/(len(y)+1)
        a = y-self.base
        z = np.vstack((a,np.eye(14)*np.sqrt(2.)))
        z /= np.linalg.norm(z,axis=0)
        self.share = z.T@z
        mat = self.kernel(self.x,self.x)
        chol = np.linalg.cholesky(mat+.35*np.eye(len(y)))
        self.factor = np.linalg.solve(chol,np.eye(len(y)))
        self.coef = self.factor.T@(self.factor@a)
        self.records = []

    @staticmethod
    def kernel(x,y):
        return np.exp(-((x[:,None]-y[None])**2).sum(-1)/18.)

    def choose(self,q,records=None):
        if records is None:
            records = self.records
        k = self.kernel(q[None],self.x)
        value = self.base+(k@self.coef)[0]
        if records:
            x,actions,labels = map(np.array,zip(*records))
            h = self.kernel(x,self.x)
            phi = h@self.factor.T
            gram = (self.kernel(x,x)-phi@phi.T)*self.share[np.ix_(actions,actions)]
            err = labels-(self.base+h@self.coef)[np.arange(len(x)),actions]
            ch = np.linalg.cholesky(gram+.35*np.eye(len(x)))
            cross = self.kernel(q[None],x)-(k@self.factor.T)@phi.T
            wt = np.linalg.solve(ch.T,np.linalg.solve(ch,err))
            value += (cross[0]*wt)@self.share[actions]
        j = int(np.argmax(value[1:]))+1
        pick = j if self.mode!='prior' and value[j]>.35 and value[j]-value[0]>.05 else 0
        return pick,value

    def verify_memory(self,history):
        assert len(history)==len(self.records)
        for (q,k,z),(t,a,y) in zip(history,self.records,strict=True):
            assert k==a and np.array_equal(q,t)
            pred = self.base+(self.kernel(t[None],self.x)@self.coef)[0]
            assert abs(z+pred[a]-y)<1.e-10


def replay(games,mode,center):
    model = Check(mode)
    visits = []
    with np.load(J.G.U.T.DATA) as f:
        limits = f['limits']
    arm = A.J.rotary.Arm()
    for i,g in enumerate(games):
        model.verify_memory(g['start']['credit_updates'])
        for j,p in enumerate(g['points']):
            for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                t,e = w['ticks'][0],c['eligibility'] or {}
                if not k or t['x'] is None:
                    assert 'program' not in e
                    continue
                q = L.W.M.key(t,center)
                a,v = model.choose(q)
                assert np.array_equal(q,e['estimate']) and e['program']==a
                if a:
                    u = L.gesture(t,limits,model.bank,a)
                    start = w['t']
                    n = min(len(u),len(w['ticks']))
                    np.testing.assert_allclose(np.array(p['actions'][start:start+n])[:,:5],u[:n],atol=1.e-12,rtol=0)
                visits.append(dict(i=i,j=j,k=k,launch=p['card']['id'],action=a,legal=c['legal'],
                    frozen=model.choose(q,[])[0],values=v.tolist(),**A.describe(arm,p,k)))
                if mode in ('online','cold'):
                    model.records.append((q,a,c['legal']))
        model.verify_memory(g['end']['credit_updates'])
    return visits


def report():
    games,summary = {},{}
    with L.study():
        for k in L.MODES:
            with L.G.study(k):
                games[k],s = L.G.W.collect('fixed')
            p = L.ROOT/k/'protocol.json'
            assert _read(p)['deck']==_read(L.ROOT/'online/protocol.json')['deck']
            visits = replay(games[k],k,_read(p)['fixed'])
            offers = [r for g in games[k] for pt in g['points'] for r in A.G.offers(pt)]
            assert len(offers)==len(visits)==s['answered']
            s.update(visits=visits,protocol=_hash(p),bounce=A.G.stats(offers),
                interventions=sum(bool(r['action']) for r in visits),
                changed=sum(r['action']!=r['frozen'] for r in visits),
                faults=A.grade([dict(paid=r['legal'],kind=r['kind']) for r in visits]))
            summary[k] = s
    changes = {k:J.differences(games['online'],games[k]) for k in L.MODES[1:]}
    net = {k:sum(r['net'] for r in v if r['actions'][0]!=r['actions'][1]) for k,v in changes.items()}
    a,b = (summary[k]['stats'] for k in ('online','prior'))
    passed = (net['prior']>=2 and net['frozen']>=1 and a['median']>=b['median']
        and a['zeros']<=b['zeros'] and summary['online']['rate']>=.99
        and all(a['total']>summary[k]['stats']['total'] for k in L.MODES[1:]))
    paths = [Path(m.__file__) for m in (L,J,A,A.G,L.G.W)]+[Path(__file__),J.G.U.T.DATA,L.BANK]
    return dict(pins=L.W.T.G.B.A.pins(paths),summary=summary,changes=changes,net=net,passed=passed)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['net'],s['passed'])
    for k,v in s['summary'].items():
        print(k,v['stats'],v['answered'],v['interventions'],v['changed'],v['bounce']['repeated'])
