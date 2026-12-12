"""Compare the learned joint policy with fixed and shuffled practice controls."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2051_policy_practice as L
from .tt4_transfer_trial import _hash,_read,_write

G,T,K,W,D,F = L.G,L.T,L.K,L.W,L.D,L.F
ROOT = Path('artifacts/tt2052_policy_transfer')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'transfer.npz'
LABELS = ['initial','average','permuted','learned']


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(L.__file__),Path(G.__file__),Path(F.E.__file__),
        L.PLAN,L.DATA,L.ROOT/'summary.json',G.ROOT/'summary.json',G.PLAN]
    for folder in [F.ROOT/'prior']+[F.E.ROOT/str(j) for j in range(4)]:
        files.extend(folder/k for k in ('protocol.json','physical.npz','summary.json'))
    _write(PLAN,dict(pins=W.T.G.B.A.pins(files),labels=LABELS,
        method='Follow TT2051 gate. Replay initial, mean target, permuted fit and '
        'final policy from the public packet on all 142 later archived approaches. '
        'In addition evaluate the same final motor with the phase moved by one '
        'control each way. Use its paired earlier outcomes to replace program 40 '
        'or add program 62. Evaluate TT2044 selection and online feedback.'))


def samples(m):
    yield from T.cases(m)
    extra = {}
    for slot in range(4):
        with F.E.study(slot):
            for item in D.load(m,0):
                r = item[0]
                if r['panel']=='1823':
                    extra[r['prefix']] = item
    for r in L.A.extra()[0][-24:]:
        yield extra[r['prefix']]
    with patch.object(F.E,'ROOT',F.ROOT),F.E.study('prior'):
        yield from D.load(m,0)


def models():
    assert _read(L.ROOT/'summary.json')['data']==_hash(L.DATA)
    with np.load(L.DATA) as data:
        motor = dict(data)
    rng = np.random.default_rng(L.SEED)
    perm = L.fit(motor['x'],rng.permutation(motor['target']))
    return motor,perm


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    rows,x,y,n = G.load()
    m0,perm = models()
    _,start,_ = L.get_base()
    _,_,optics,_ = F.E.bank()
    a,m,sim = L.setup(0)
    results = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,p,w,c,latch) in enumerate(samples(m),n):
            assert r['prefix']==rows[i]['prefix']
            t = w['ticks'][0]
            v = W.key([t],None,0)
            np.testing.assert_array_equal(v,x[i])
            q,eta = K.predict(t['x'],optics)
            z = np.vstack([start,m0['base'],L.infer(v,perm),L.infer(v,m0)])
            u = np.concatenate([T.motion(t['ref'],m.limits,q,eta,z),
                 *[T.motion(t['ref'],m.limits,q,eta+j,z[-1]) for j in (-1,1)]])
            s = D.score(a,sim,c,latch,u)
            assert s['legal'][0]==y[i,L.START]
            results.append({k:s[k] for k in ('legal','approach','landing','exit')})
    assert len(results)==142
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in results]) for k in results[0]})


def report():
    rows,x,y,n = G.load()
    with np.load(DATA) as f:
        paid = f['legal'].astype(bool)
    np.testing.assert_array_equal(paid[:,0],y[n:,L.START])
    direct = {k:dict(wins=int(v.sum()),main=int(v[:87].sum()),extra=int(v[87:111].sum()),
                     recent=int(v[111:].sum()),saved=int((v&~y[n:,0]).sum()),
                     lost=int((~v&y[n:,0]).sum())) for k,v in zip(LABELS,paid.T[:4],strict=True)}
    m,_ = models()
    train,held = y[:L.N],y[n:]
    modes = {}
    for k in ('existing','replace','add'):
        def extend(tab,new):
            if k=='add':
                return np.column_stack([tab,new])
            tab = tab.copy()
            if k=='replace':
                tab[:,L.START] = new
            return tab
        yy = extend(train,m['final'][:,0,0].astype(bool))
        ht = extend(held,paid[:,3])
        modes[k] = {name:G.trial(G.R.Credit(x[:L.N],yy,name),x[n:],ht) for name in
                    ('online','frozen','wins','losses','cold')}
    assert modes['existing']['online']==_read(G.ROOT/'summary.json')['results']['133']['existing']
    a,b,c,d = (direct[k]['wins'] for k in LABELS)
    goal = modes['existing']['online']['all']['total']+3
    test = [k for k in ('add','replace') if modes[k]['online']['all']['total']>=max(
        goal,modes[k]['frozen']['all']['total'])]
    return dict(plan=_hash(PLAN),data=_hash(DATA),direct=direct,selectors=modes,
                stable=int(paid[:,3:].all(1).sum()),passed=d>=a+8 and d>max(b,c),passed_selector=test)


if __name__=='__main__':
    design()
    run()
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['direct'],s['passed'],s['passed_selector'],s['stable'])
    for k,v in s['selectors'].items():
        print(k,{m:z['all']['total'] for m,z in v.items()},v['online']['all'])
