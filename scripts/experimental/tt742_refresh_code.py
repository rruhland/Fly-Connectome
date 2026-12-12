"""Issue one joint command from a repeatedly corrected compact movement forecast."""
from pathlib import Path
from time import process_time
from multiprocessing import get_context
import sys
import numpy as np
from . import tt741_code_fidelity as Q
from .tt4_transfer_trial import _read,_write,_hash

P,U,L,M,H = Q.P,Q.P.U,Q.L,Q.M,Q.C.H
ROOT = Path('artifacts/tt742_refresh_code')
PLAN = ROOT/'protocol.json'
BANK = ROOT/'memory.npz'
ROLES = ('drive','cue','blocks','refresh','dense','start_only')


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    Q.check()
    src = Q.ROOT/'summary.json'
    assert _read(src)['stats']['advance']
    files = [Path(__file__),Path(P.__file__),Path(Q.__file__),Path(U.R.__file__),Path(H.__file__),
             U.E.F.CPP,Q.PLAN,src,H.ROOT/'summary.json',M.F.MODEL,Q.BANK]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT712 practice, 349 public approaches including all 44 TT738 cases. From 960 '
        'nonoverlapping TT476 motions store each optical reading from cue through cue +10, '
        'the TT741 cosine40 code and the full feedback drive. Estimate coefficients using the '
        'latest reading and local affine regression. At each tick use the corresponding row '
        'of the decoded motion with current encoder feedback. Compare predicting once, updating '
        'at ticks 5 and 10, every tick to +10, the same every-tick prediction without compression, '
        'and the refreshed compressed preparation with unchanged TT655 at +10. Rehearse original '
        'TT708 in the same model. Same archived optical stream for all. No TT738 labels in fit.',
        gate='Require refreshed code to save >=6 net vs TT708 with <=5 losses, no extra first '
        'failures and to exceed cue-only. Report the gap to full teacher assistance on TT738. '
        'If it fails, test no further refresh clocks for this rule.'))


def check():
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())


def fit():
    check()
    start = process_time()
    keys = []
    for g in M.F.check()['games']:
        for h,t,*_ in M.F.D.E.T.examples(g):
            keys.append([L.key(h[l]['x']) for l in range(t-10,t+1)])
    x = np.array(keys)
    with np.load(M.F.MODEL) as z:
        y = P.lessons(z['gain'])
    with np.load(Q.BANK) as z:
        np.testing.assert_array_equal(x[:,0],z['x'])
        np.testing.assert_array_equal(Q.code(y),z['y'])
    with np.load(L.BANK) as z:
        np.testing.assert_array_equal(x[:,::5],z['x'])
    np.savez_compressed(BANK,x=x,drives=y)
    _write(ROOT/'fit.json',dict(protocol=_hash(PLAN),bank=_hash(BANK),cpu=process_time()-start))


class Policy:
    def __init__(self):
        with np.load(BANK) as z:
            y = z['drives']
            self.keys = z['x']
        # Regress code and dense comparisons over identical neighbors in one solve.
        labels = np.c_[Q.code(y),y.reshape(len(y),100)]
        self.policy = [M.F.D.E.T.J.Prior(x,labels) for x in self.keys.transpose(1,0,2)]

    def read(self,j,x):
        v = self.policy[j].predict(L.key(x))
        return Q.decode(v[:40])[0],v[40:].reshape(20,5)

    def build(self,history):
        estimates = [self.read(j,o['x']) for j,o in enumerate(history)]
        return np.stack([np.stack([estimates[0][0][j],estimates[min(10,j//5*5)][0][j],
                                   estimates[min(10,j)][0][j],estimates[min(10,j)][1][j]])
                         for j in range(20)],axis=1)


def cases(role):
    rows,meta = H.collect(role)
    assert meta['files']==_read(H.ROOT/'summary.json')['results'][role]['files']
    prior = Policy()
    files = {}
    for r in rows:
        c = r['case']
        f = c['origin']
        if f not in files:
            files[f] = _read(Path(f))
        actions = files[f]['points'][c['point']]['actions']
        t = r['onset']
        assert Q.C.digest_json(actions[:t+10])==r['prefix']
        h = r['history'][:25]
        yield h,actions[t:t+10],prior.build(h[14:25]),c,r['first']


def trial(item):
    start = process_time()
    h,base,d,c,first = item
    limits = M.D.prior.limits()
    a = U.actor
    def evaluate(early,late):
        def command(j,x,q,prev,ref):
            return np.array(base[j]) if early is None else a.act('optical',early[j],q,prev,ref,limits)
        body = U.R.prepare(U.T.grader,h,limits,command)
        return U.E.grade(U.T.grader,np.stack(late),a.gain,*body,limits[0])
    out = [evaluate(None,[d[3,10:]])[0]]
    for j in range(4):
        if j==2:
            refreshed,hybrid = evaluate(d[2],[d[2,10:],d[3,10:]])
            out.append(refreshed)
        else:
            out.append(evaluate(d[j],[d[j,10:]])[0])
    return np.stack([*out,hybrid]),process_time()-start


def stats(v,first):
    ok = v[:,:,1].astype(bool)
    good,bad = ok&~ok[:,:1],~ok&ok[:,:1]
    n = ok.sum(0)
    return dict(legal=n.tolist(),saves=good.sum(0).tolist(),losses=bad.sum(0).tolist(),
               opening=ok[first].sum(0).tolist(),
               advance=bool(n[3]>=n[0]+6 and sum(bad[:,3])<=5 and n[3]>n[1] and sum(good[first,3])>=sum(bad[first,3])))


def run():
    check()
    f = _read(ROOT/'fit.json')
    assert f['bank']==_hash(BANK) and f['protocol']==_hash(PLAN)
    start = process_time()
    rows = list(cases('practice'))
    prep = process_time()-start
    U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=U.init) as pool:
        y,cpu = zip(*pool.map(trial,rows,chunksize=2))
    v = np.stack(y)
    first = np.array([r[-1] for r in rows])
    paid = np.array([r[-2]['paid'] for r in rows])
    subset = first|~paid
    assert sum(subset)==44
    a = stats(v,first)
    a.update(cohort=stats(v[subset],first[subset]),cpu=sum(cpu),prep=prep)
    np.testing.assert_allclose(v[subset,0],np.array(_read(P.ROOT/'summary.json')['grades'])[:,0],atol=1.e-9,rtol=0.)
    print(a)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),fit=_hash(ROOT/'fit.json'),roles=ROLES,
        stats=a,grades=v.tolist(),arrivals=[r[-2]['arrival'] for r in rows]))


if __name__=='__main__':
    {'design':design,'fit':fit,'run':run}[sys.argv[1]]()
