"""How much of a late error signal is predictable before the finish?"""
from pathlib import Path
import sys
import numpy as np
from . import tt1544_bounce_pressure as B, tt1453_motion_prior as A, tt1155_practice_archive as R
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1546_early_alert')
PLAN = ROOT/'protocol.json'
D = A.D
ROLES = ['late','onset','early','online','cold','distilled','shuffled']


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(D.__file__),Path(R.__file__),Path(A.__file__),A.PLAN,
        D.ROOT/'summary.json',B.PLAN,B.ROOT/'summary.json',B.F.ROOT/'summary.json']
    files += [Path(r['f']) for r in _read(D.ROOT/'summary.json')['rows']]
    for n in (1451,1502,1507,1543):
        f = ROOT.parent/B.SOURCES[n]
        files.append(f/'prior.json')
        files.extend(f.glob('prior-??.json.gz'))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Use incumbent direct stroke public award as feedback. Forecast a fault '
        'at onset and +6. Compare historical TT994 late alert at +10, learned onset '
        'and +6 alert, frozen vs incremental earlier experience vs cold, and '
        'distillation of the late alert. Exclude common launches and releases. '
        'Train from TT1430, TT1451, TT1502, TT1507 and test TT1543 sequentially. '
        'Also cross-check TT1502 and TT1507 separately using only older series. '
        'Online versions add only completed observations, including same game. '
        'No action changes or own outcomes before issue. Historical after seeing '
        'late alert. Compare discrimination and cost at fixed 0.5. No streak claim.',
        gate='Require +6 online AUC >=.80 on TT1543 and pooled two earlier panels, '
        'above shuffled and cold on each, at least half of TT1543 losses warned '
        'with at most three displaced wins at threshold 0.5.',
        roles=ROLES,center=_read(A.PLAN)['center']))


def key(ticks,center):
    a = A.key(ticks[0],center)
    t = ticks[6]
    x,y,z,vx,vy,vz = t['x']
    dt = (-1.53-y)/min(-.5,vy)
    # Project just this public observation. A pre-bounce projection uses a
    # fixed speed ratio and rise ratio as approximate feature scales.
    tb = (vz+np.sqrt(max(.0,vz*vz+19.62*(z-.78))))/9.81
    if vz<0 and 0<tb<dt:
        rest = (dt-tb)/.88
        height = .78+.87*(9.81*tb-vz)*rest-4.905*rest**2
        dt = tb+rest
    else:
        height = z+vz*dt-4.905*dt*dt
    s = A.side(ticks[0]['x'])
    q,prev,ref = A.fold([t['q'],ticks[5]['q'],t['ref']],s,center)
    projected = -s*(x+vx*(-1.53-y)/min(-.5,vy))
    return a,np.r_[projected/.08,(height-1.)/.07,dt/.045,s*vx/.9,vy/.75,
        q/[.35,.20,.25,.35,.35],(ref-q)/.15,(q-prev)/.065]


def case(pt,k,center):
    w,c = pt['windows'][k],pt['credit'][k]
    onset,early = key(w['ticks'][:7],center)
    late = ((c['eligibility'] or {}).get('reflex') or {}).get('offered',False)
    return dict(launch=pt['card']['id'],release=R.finger(pt['shot']),onset=onset.tolist(),
                early=early.tolist(),late=int(late),fault=int(not c['legal']))


def data(p):
    out = {'mixed':[]}
    for r in _read(D.ROOT/'summary.json')['rows']:
        pt = D.read(Path(r['f']))['points'][r['point']]
        out['mixed'].append(case(pt,r['leg'],p['center']))
    for n in (1451,1502,1507,1543):
        folder = ROOT.parent/B.SOURCES[n]
        out[str(n)] = []
        for i,h in enumerate(_read(folder/'prior.json')['files']):
            f = folder/f'prior-{i:02}.json.gz'
            assert _hash(f)==h
            for pt in _read(f)['points']:
                for k in range(1,len(pt['windows'])):
                    out[str(n)].append(case(pt,k,p['center']))
    return out


def predict(train,r,name='early',label='fault',shuffle=False):
    if not train:
        return .5
    x = np.array([t[name] for t in train]+[r[name]])
    d2 = ((x[:,None]-x[None])**2).sum(2)
    kernel = np.exp(-d2/(2*(3. if name=='onset' else 4.)**2))
    y = np.array([t[label] for t in train],float)
    if shuffle:
        y = np.random.default_rng(15461212).permutation(y)
    alpha = np.linalg.solve(kernel[:-1,:-1]+.35*np.eye(len(y)),y-.5)
    return float(.5+kernel[-1,:-1]@alpha)


def evaluate(earlier,test):
    ids = {r['launch'] for r in test}
    releases = {r['release'] for r in test}
    train = [r for r in earlier if r['launch'] not in ids and r['release'] not in releases]
    rows = []
    for i,r in enumerate(test):
        past = test[:i]
        scores = [r['late'],predict(train,r,'onset'),predict(train,r),predict(train+past,r),
                  predict(past,r),predict(train,r,label='late'),predict(train,r,shuffle=True)]
        rows.append(dict(fault=r['fault'],scores=scores,launch=r['launch']))
    return dict(n=len(train),rows=rows,stats=stats(rows))


def stats(rows):
    y = np.array([r['fault'] for r in rows],bool)
    x = np.array([r['scores'] for r in rows])
    diff = x[y,None,:]-x[None,~y,:]
    return dict(auc=((diff>0)+.5*(diff==0)).mean((0,1)).round(4).tolist(),faults=int(sum(y)),
                warned=(x[y]>.5).sum(0).tolist(),false=(x[~y]>.5).sum(0).tolist())


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    d = data(p)
    train = d['mixed']+d['1451']
    score = {}
    for k in ('1502','1507','1543'):
        score[k] = evaluate(train,d[k])
        train += d[k]
    a = stats(score['1502']['rows']+score['1507']['rows'])
    b = score['1543']['stats']
    ok = all(s['auc'][3]>=.8 and s['auc'][3]>max(s['auc'][4],s['auc'][6]) for s in (a,b))
    ok = ok and b['warned'][3]*2>=b['faults'] and b['false'][3]<=3
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=score,earlier=a,passed=ok))
    print(ROLES,a,b,ok)


if __name__=='__main__':
    globals()[sys.argv[1]]()
