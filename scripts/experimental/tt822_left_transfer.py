"""Retrieve and align successful movements on mixed practice from public observations."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt821_left_course as L, tt813_bounce_transfer as B
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

C,P,T = L.C,L.P,L.C.T
S,A,O = T.S,T.A,T.O
ROOT = Path('artifacts/tt822_left_transfer')
PLAN = ROOT/'protocol.json'


def source(i):
    return L.ROOT/f'point-{i:02}.json.gz'


def cue(x):
    return L.projection(x)<-.30


def key(x):
    k = B.project(x)[0] if B.descending(x) else B.B.Q.project(x)
    return k/np.array([2.,.036,.055,.68,.52,1.])


class Wing:
    def __init__(self,m):
        self.actor = m.actor
        self.drives = []
        self.views = []
        self.labels = []
        for i in range(len(_read(C.PLAN)['cases'])):
            r = _read(C.path(i))
            if not r['replay']['legal']:
                continue
            h = r['history']
            self.views.append([key(v['x']) for v in h[14:25]])
            self.labels.append(not r['case']['paid'])
            d = np.zeros((28,5))
            for j,u in enumerate(r['tape'][:28]):
                v = h[14+j]
                body = B.B.F.B.body(v['q'],h[13+j]['q'],v['ref'])
                d[j] = np.asarray(u[:5])+self.actor.gain@body
            self.drives.append(d)
        self.drives = np.stack(self.drives)
        self.views = np.array(self.views)
        self.labels = np.asarray(self.labels)

    def weights(self,j,x):
        diff = self.views[:,j]-key(x)
        dist = np.sum(diff*diff,axis=1)
        w = np.exp(-.5*(dist-dist.min()))
        return w/w.sum(),diff[:,0]*2

    def use(self,x):
        w,_ = self.weights(0,x)
        return float(w@self.labels)

    def read(self,j,x):
        w,lag = self.weights(j,x)
        # Fractional phase advance when a demonstration has farther to travel.
        sample = j+np.clip(lag,-2.5,2.5)[:,None]+np.arange(14)
        return np.einsum('i,ijk->jk',w,B.B.Q.sample(self.drives,sample))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(L.ROOT/'course.json')['advance'] and _read(C.ROOT/'summary.json')['advance']
    files = [Path(m.__file__) for m in (C,P,T,L,L.J,L.J.D,B,B.B.Q,B.B.F.B)]
    files += [Path(__file__),L.PLAN,C.PLAN,L.ROOT/'course.json',L.ROOT/'summary.json',
              C.ROOT/'summary.json',C.ROOT/'resume.json']
    files.extend(C.path(i) for i in range(len(_read(C.PLAN)['cases'])))
    cases = []
    for i in range(18):
        f = source(i)
        files.append(f)
        p = _read(f)['point']
        for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
            if not cue(w['ticks'][0]['x']):
                continue
            cases.append(dict(idx=len(cases),parent=i,leg=k,t=w['t'],paid=c['legal'],
                arrival=A.receipts.arrival(p['events'],p['placements']['delivered'][k])))
    jobs = [[],[],[],[]]
    for c in sorted(cases,key=lambda c:-c['t']):
        min(jobs,key=lambda q:sum(v['t']+250 for v in q)).append(c)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},jobs=jobs,
        method='TT820 nine successful coach examples. Memorize optical phase and '
        'closed-loop drive. On projected x<-.30 at first cue estimate need as '
        'local weighted fraction of paired examples repairing mistakes. Activate '
        'if at least half. Every tick through +10 register time and read all drives '
        'by interpolating about that phase, averaged with optical kernel weights. '
        'Then complete with encoder feedback. Stop on exit. No planning at deployment. '
        'Compare imitation regardless of need and unchanged TT821. Baseline scores '
        'seen. Historical independent starts. No counterfactual training on test. '
        'Live native at onset with public inputs, verify every altered suffix.',
        gate='Need >=4 net saves, <=1 loss and positive net on both halves of '
        'TT821. Compare against unconditional teacher imitation. For credit from '
        'prior successes and faults require strict improvement over imitation. '
        'Stop this phase alignment if neither meets the movement gate.'))
    print(len(cases),flush=True)


def trial(m,c):
    p = _read(source(c['parent']))['point']
    w = p['windows'][c['leg']]
    t = w['t']
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    history,tape = [],[]
    active = True
    for j in range(t+170):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(j,wide,q)
        if j<t:
            u = np.array(p['actions'][j])
        else:
            b = j-t
            if b==0:
                state = O.save(a)
                assert x.tolist()==w['ticks'][0]['x'] and cue(x)
                assert prev.tolist()==w['pre'][-1]['q']
                need = m.use(x)
            if x is not None and x[4]>.85:
                active = False
            if b<=10 and x is not None and x[4]<-.85:
                start = b
                block = m.read(b,x)
            u = (m.actor.act('optical',block[b-start],q,prev,ref,(stride,lo,hi))
                 if active and b-start<len(block) else np.zeros(6))
            if b<24:
                history.append(dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist()))
                tape.append(u.tolist())
        end,cap,info = O.advance(a,u)
        assert not cap
        prev,ref = q,np.clip(ref+stride*u,lo,hi)
        if end or (j>=t and any(e['kind']=='legal_return' and e['side']==1 for e in info['events'])):
            break
    assert history[0]==w['ticks'][0]
    o = O.rally_outcomes(a.events)[c['leg']]
    digest = digest_json(a.events)
    replay = O.branch(c,state,np.array(tape))
    assert (replay['legal'],replay['ticks'],replay['events'])==(o['legal'],j-t+1,digest)
    return dict(case=c,history=history,tape=tape,replay=replay,need=need)


def path(c):
    return ROOT/f"trial-{c['idx']:02}.json.gz"


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    return p


def run(i):
    p = check()
    S.C.worker([i])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = Wing(L.J.D.Motor())
    with patch.object(P,'family',L.family),patch.object(S.M.C.core,'draw',P.draw):
        for c in p['jobs'][i]:
            f = path(c)
            if f.exists():
                assert _read(f)['protocol']==_hash(PLAN)
                continue
            start = process_time()
            with S.C.NEAR.local.partner.enabled([]),P.broadened(a):
                result = trial(m,c)
            _write(f,dict(protocol=_hash(PLAN),cpu=process_time()-start,**result))
            print(i,c['idx'],c['paid'],result['replay']['legal'],round(result['need'],2),flush=True)


def stats(rows):
    y = np.array([r['legal'] for r in rows])
    return dict(n=len(y),legal=y.sum(0).tolist(),gain=(y&~y[:,:1]).sum(0).tolist(),
                loss=(~y&y[:,:1]).sum(0).tolist())


def report():
    p = check()
    rows = []
    for c in sorted(sum(p['jobs'],[]),key=lambda c:c['idx']):
        z = _read(path(c))
        assert z['case']==c and z['protocol']==_hash(PLAN)
        assert z['replay']['commands']==digest_json(z['tape'])
        a,b = c['paid'],z['replay']['legal']
        rows.append(dict(c,need=z['need'],legal=[a,b,b if z['need']>=.5 else a],
            cpu=z['cpu'],file=_hash(path(c))))
    s = stats(rows)
    halves = [stats([r for r in rows if r['parent']//9==j]) for j in range(2)]
    def gate(i):
        return (s['legal'][i]>=s['legal'][0]+4 and s['loss'][i]<=1 and
                all(h['legal'][i]>h['legal'][0] for h in halves))
    print(s,halves,gate(1),gate(2))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,pooled=s,halves=halves,
        imitate=gate(1),paired=gate(2),credit=gate(2) and s['legal'][2]>s['legal'][1],
        cpu=sum(v['cpu'] for v in rows)))


if __name__=='__main__':
    arg = sys.argv[1]
    globals()[arg]() if arg in ('design','report') else run(int(arg))
