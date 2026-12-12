"""Does a bank of demonstrations on pupil-induced flights repair the density shift?"""
from pathlib import Path
from time import process_time
from multiprocessing import get_context
import sys
import numpy as np
from . import tt780_onset_transfer as D, tt703_teacher_setup as B, tt704_next_coach as K
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

A,C,U = D.A,D.C,D.U
T = A.T
Q,J = T.Q,T.Q.C
ROOT = Path('artifacts/tt781_induced_flights')
PLAN = ROOT/'protocol.json'
ROLES = ('current','pooled','anchored','only_rescues','future')


def archives():
    for f in sorted(B.ROOT.glob('branch-*-0.json.gz')):
        yield 'setup',f
    for f in sorted(K.ROOT.glob('next-*.json.gz')):
        yield 'following',f
    for i in range(44):
        yield 'drive',J.path(i)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    A.check()
    files = [Path(v.__file__) for v in (B,K,J,C,D,A,T,Q)]
    files += [Path(__file__),B.PLAN,K.PLAN,J.PLAN,A.PLAN,D.PLAN,D.ROOT/'summary.json',T.BANK]
    files.extend(f for _,f in archives())
    assert len(list(archives()))==113
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Take 32 TT703 teacher successes on TT553 trajectories once per parent, TT704 '
        'follow-ups and TT738 teacher demonstrations. Remove failed teacher and duplicate '
        'onsets and require distinct test cues. Fit TT742 full drive on pooled earlier '
        'demonstrations. Compare prior, pooling, halfway policy interpolation and pooling '
        'only successful rescues of earlier failures. No TT775/778 examples. Same TT780 '
        'lagged ordinary test and original height correction, before TT766 activation on '
        'ordinary branch only. Diagnostic future supplies exact +10 reading to the original '
        'bank for all prior 10 rates. Unavailable at deployment. TT670 practice only.',
        gate='Native pilot if a causal change earns >=4 net, loses <=3, no opening lost, '
        'positive on both, >=3 actual faults repaired from nominal failures. Future needs '
        '>=4 net and <=4 losses to support learning to forecast the later reading.'))


def records():
    seen = set()
    for source,f in archives():
        z = _read(f)
        if source=='drive':
            assert z['protocol']==_hash(J.PLAN)
            h = z['history'][14:]
            old = z['history'][13]
            won,rescue = z['replay']['legal'],not z['case']['paid']
        else:
            assert z['protocol']==_hash(K.PLAN if source=='following' else B.PLAN)
            h = z['public_suffix']
            cut = z['second_cut'] if source=='following' else z['cut']
            assert all(cut[v]==h[0][v] for v in ('x','q','ref'))
            old = dict(q=cut['prev'])
            won,rescue = z['target']['legal'],not z.get('stock',True)
        key = digest_json(h[0]['x'])
        if won and key not in seen:
            seen.add(key)
            yield source,key,rescue,[old]+h[:21]


def fit():
    with np.load(T.BANK) as b:
        x = b['x']
        y = b['drives']
    with np.load(T.M.F.MODEL) as b:
        gain = b['gain']
    stride = T.M.D.prior.limits()[0]
    data = list(records())
    mask = np.array([v[2] for v in data])
    keys,values = [],[]
    for _,_,_,h in data:
        rates = np.diff([v['ref'] for v in h[1:]],axis=0)/stride
        assert rates.shape==(20,6) and abs(rates).max()<.800001
        keys.append([T.L.key(o['x']) for o in h[1:12]])
        values.append(T.P.encode(h,rates,gain))
    def policy(ids):
        labels = Q.code(np.concatenate([y,np.array(values)[ids]]))
        z = np.concatenate([x,np.array(keys)[ids]])
        return [T.M.F.D.E.T.J.Prior(v,labels) for v in z.transpose(1,0,2)]
    counts = {name:sum(v[0]==name for v in data) for name in ('setup','following','drive')}
    counts.update(unique=len(data),rescues=int(sum(mask)))
    return policy(slice(None)),policy(mask),{r[1] for r in data},counts


def read(policy,h):
    codes = np.stack([b.predict(T.L.key(h[j+14]['x'])) for j,b in enumerate(policy)])
    return Q.decode(codes)[np.minimum(np.arange(20),10),np.arange(20)]


def trial(item):
    start = process_time()
    h,drives = item
    v = []
    for d in drives:
        body = A.prepare(h,d)
        late = A.finish(A.motor,d[10:],h[-1]['x'],body)
        v.append(A.grades(body,[late])[0])
    return np.stack(v).tolist(),process_time()-start


def run():
    for f in (PLAN,D.PLAN):
        assert all(_hash(Path(k))==h for k,h in _read(f)['pins'].items())
    start = process_time()
    pooled,only,ids,counts = fit()
    prior = T.Policy()
    old = _read(D.ROOT/'summary.json')['rows']
    tasks,rows = [],[]
    for (r,(h,d,_,_)),o in zip(D.examples(),old,strict=True):
        assert all(r[k]==o[k] for k in r)
        assert digest_json(h[14]['x']) not in ids
        p = read(pooled,h)
        future = prior.read(10,h[24]['x'])[0]
        tasks.append((h,[d,p,(d+p)/2,read(only,h),future]))
        rows.append(r)
    prep = process_time()-start
    U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=A.init) as pool:
        jobs = pool.map(trial,tasks,chunksize=2)
    for r,o,(v,_) in zip(rows,old,jobs,strict=True):
        assert v[0]==o['grades'][0]
        r.update(grades=v)
    panels = {k:D.stats([r for r in rows if r['panel']==k]) for k in D.PANELS}
    z = D.stats(rows)
    ok = [ROLES[j] for j in (1,2,3) if z['wins'][j]>=z['wins'][0]+4 and z['loss'][j]<=3 and
          not z['opening_losses'][j] and z['native_fault_gains'][j]>=3 and
          all(v['wins'][j]>v['wins'][0] for v in panels.values())]
    oracle = z['wins'][-1]>=z['wins'][0]+4 and z['loss'][-1]<=4
    print(counts,panels,z,ok,oracle)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,panels=panels,overall=z,roles=ROLES,
        advance=ok,forecast=oracle,counts=counts,prep=prep,cpu=sum(t for _,t in jobs)))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
