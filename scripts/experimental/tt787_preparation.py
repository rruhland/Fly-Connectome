"""Can lessons teach an early boundary on the approaching paddle state?"""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import tt783_cross_roster as X, tt738_drive_coach as J, tt778_short_teacher as H
from . import tt395_optical_board as O
from .tt4_transfer_trial import _read,_hash,_write
from .tt19_view_full_game import digest_json

ROOT = Path('artifacts/tt787_preparation')
PLAN = ROOT/'protocol.json'
ROLES = ('repair','old','signed_shuffle','fault','wide')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(f.__file__) for f in (O,X,J,H,J.H,X.C)]
    files += [Path(__file__),O.MAP,J.PLAN,H.PLAN,X.PLAN,X.C.PLAN]
    for m in (H,J):
        files += sorted(m.ROOT.glob('lesson-*.json.gz'))
    files += sorted(J.H.ROOT.glob('practice-*.json.gz'))
    for i in range(24):
        files.extend([X.C.path('carry',i),X.C.resolve('carry',i)[0],X.path('transfer',i),
                      Path(_read(X.path('transfer',i))['origin'])])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Independent proposal for a learned early paddle constraint. At +6..9 convert '
        'the latest two encoder poses by the existing camera calibration. Compare center x,z '
        'to the projected ball at y=-1.53, normal x,z to incoming direction and normal '
        'speed. For two phases whiten mean failed minus rescued displacement with regularized '
        'winning covariance. Compare old teacher, cumulative teacher, randomly reversed pair '
        'signs, actual fault vs win mean, and absolute projected width alone. Use same camera '
        'for both branches in training. Initial historical TT712 wins/faults and TT738 pairs. '
        'Evaluate unchanged on TT775, then include TT775 and TT778 for TT783. Distinct roots. '
        'Ordinary motion only. Flag an excursion beyond the 97th percentile of max phase '
        'scores on earlier wins. Measure all later controls including compact. Also report '
        'rank AUC independently of chosen threshold. No actor changes.',
        gate='Advance a learned boundary to movement rehearsal if >=4 ordinary lateral faults '
        'flagged on TT783 with <=35 flagged wins overall and lateral AUC >=.70 on both '
        'panels, better than sign shuffle. Test whether adding TT778 helps separately.'))


def features(mapper,h,body=None):
    pts = h[20:24]
    body = body if body is not None else h
    q = np.array([o['q'][:5] for o in body[19:24]])
    poses = mapper.predict(q)
    p,n = poses[1:,:3],poses[1:,3:]
    x = np.array([o['x'] for o in pts])
    assert np.all(x[:,4]<-.85)
    t = (-1.53-x[:,1])/x[:,4]
    b = x[:,:3]+t[:,None]*x[:,3:]
    b[:,2] -= 4.905*t**2
    vel = x[:,3:].copy()
    vel[:,2] -= 9.81*t
    vel /= np.linalg.norm(vel,axis=1,keepdims=True)
    v = np.sum(np.diff(poses[:,:3],axis=0)*60*n,axis=1)
    a = np.c_[(p-b)[:,[0,2]],(n+vel)[:,[0,2]],v]
    return a,np.abs(b[:,0])


def sample(m,c,h,lesson=None):
    a,w = features(m,h)
    delta = None
    if lesson is not None and not c['paid'] and lesson['replay']['legal']:
        v = lesson['history']
        assert h[:15]==v[:15] and all(o['x'][4]<-.85 for o in v[20:24])
        delta = a-features(m,h,v)[0]
    return dict(c,uid=digest_json(h[14]['x']),a=a,w=w,delta=delta)


def data():
    m = O.BodyMap()
    book = {z['case']['arrival']:z for z in (_read(J.path(i)) for i in range(44))}
    rows = []
    for r in J.H.collect('practice')[0]:
        c = r['case']
        rows.append(sample(m,dict(parent=c['parent'],paid=c['paid']),r['history'],book.get(c['arrival'])))
    yield rows
    lessons = {z['case']['parent']:z for z in (_read(H.ROOT/f'lesson-{i:02}.json.gz') for i in range(16))}
    for later in (False,True):
        rows = []
        for i in range(24):
            g = X.origin(_read(X.path('transfer',i))) if later else X.C.resolve('carry',i)[1]
            for j,p in enumerate(g['points']):
                for k,(w,v) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    if v['eligibility'].get('slow'):
                        continue
                    c = dict(i=i,j=j,k=k,parent=g['points'][0]['card']['id'],paid=v['legal'],
                             lateral=p['card']['exposure']=='lateral',opening=k==0 and not p['opening_count'])
                    lesson = None if later or v['legal'] else lessons.get(i)
                    rows.append(sample(m,c,w['pre']+w['ticks'],lesson))
        yield rows


def fit(training,role):
    a = np.stack([v['a'] for v in training])
    y = np.array([v['paid'] for v in training])
    d = np.stack([v['delta'] for v in training if v['delta'] is not None])
    if role=='signed_shuffle':
        d *= np.random.default_rng(787).choice([-1,1],size=(len(d),1,1))
    delta = a[~y].mean(0)-a[y].mean(0) if role=='fault' else d.mean(0)
    mu = a[y].mean(0)
    beta = []
    for j in (0,2):
        x = (a[y]-mu)[:,j:j+2].reshape(-1,5)
        cov = np.cov(x.T)
        w = np.linalg.solve(cov+.2*np.diag(np.diag(cov)),delta[j:j+2].mean(0))
        beta.extend([w/np.sqrt(w@cov@w)]*2)
    def score(row):
        if role=='wide':
            return row['w'].max()
        return ((row['a']-mu)*beta).sum(1).max()
    cut = np.quantile([score(v) for v in training if v['paid']],.97)
    return score,cut


def stats(rows):
    v = np.array([z['scores'] for z in rows])
    y = np.array([z['paid'] for z in rows])
    diff = v[~y,None]-v[None,y]
    return dict(wins=int(y.sum()),faults=int((~y).sum()),flagged_wins=(v[y]>0).sum(0).tolist(),
                flagged_faults=(v[~y]>0).sum(0).tolist(),auc=((diff>0)+.5*(diff==0)).mean((0,1)).tolist())


def run():
    assert all(_hash(Path(k))==d for k,d in _read(PLAN)['pins'].items())
    start = process_time()
    prior,first,last = data()
    results = {}
    for name,training,test in [('TT775',prior,first),('TT783',prior+first,last)]:
        for k in ('uid','parent'):
            assert not {r[k] for r in test}&{r[k] for r in training}
        policies = [fit(prior if role=='old' else training,role) for role in ROLES]
        rows = [dict({k:r[k] for k in ('i','j','k','paid','lateral','opening')},
                     scores=[float(f(r)-b) for f,b in policies]) for r in test]
        s = dict(n=len(training),pairs=sum(v['delta'] is not None for v in training),
                 all=stats(rows),lateral=stats([r for r in rows if r['lateral']]))
        print(name,s)
        results[name] = dict(s,rows=rows)
    a,b = results.values()
    ok = [k for j,k in enumerate(ROLES) if k in ('repair','fault') and
          b['lateral']['flagged_faults'][j]>=4 and b['all']['flagged_wins'][j]<=35 and
          all(s['lateral']['auc'][j]>=.70 and s['lateral']['auc'][j]>s['lateral']['auc'][2] for s in (a,b))]
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,advance=ok,results=results,
                                    cpu=process_time()-start))
    print('advance',ok)


if __name__=='__main__':
    globals()[sys.argv[1]]()
