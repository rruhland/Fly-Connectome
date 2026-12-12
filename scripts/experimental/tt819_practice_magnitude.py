"""Learn correction magnitude from paired native practice and test on subsequent starts."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt818_landing_response as T
from .tt4_transfer_trial import _read,_write,_hash

W,D = T.W,T.D
ROOT = Path('artifacts/tt819_practice_magnitude')
PLAN = ROOT/'protocol.json'
DOSES = [0.,.5,1.]
ROLES = ('original','half','full','locked','reset','positive','negative','carry')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(T.ROOT/'summary.json')
    assert not s['advance'] and s['pooled']['net']>0
    p = _read(T.PLAN)
    files = [Path(__file__),Path(T.__file__),T.PLAN,T.ROOT/'summary.json']
    files.extend(T.ROOT/k for k in s['files'])
    _write(PLAN,dict(pins=dict(p['pins'],**{str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}),
        jobs=p['jobs'],method='TT818 native pairs gave 11 saves, four losses. '
        'Keep every shot on both tails. Measure the intermediate drive on identical '
        'physical prefixes through award. Reissue tape and original commands. In order '
        'of the 96 source starts predict with a running paired success advantage '
        'over no movement change. Charge 1/2 unit of prior evidence against half '
        'strength, one unit against full. A baseline fault rewards successful '
        'repairs. A baseline success penalizes any spoilage twice. One global '
        'response gain for both tails. Accumulate paired practice only after each '
        'prediction. Compare reset each start, locked after TT775, baseline wins '
        'only and baseline faults only. This is teaching by replay, requiring '
        'multiple physical executions in practice. No learner access to simulator '
        'state. First and full labels known when designing. No game claims.',
        gate='On all 68 for movement require >=7 net native gains over zero, <=1 loss, '
        'no spoiled opening and positive on >=2 panels. For learning require carry '
        'passes, strictly beats reset and both one-sided updates, and at least '
        'matches best fixed nonzero on panels after TT775. Half may independently '
        'advance under the movement gate with more total wins than full. Stop '
        'magnitude work after this, no further strength tuning.'))


def branch(m,pt,k):
    w = pt['windows'][k]
    c = pt['credit'][k]
    d,e,u,r = T.decode(m,w)
    assert e=={key:v for key,v in c['eligibility'].items() if key!='clock'}
    a = W.S.M.WORLD[0][0]
    case = dict(leg=k,arrival=W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
    state = W.O.save(a)
    results = [W.V.N.execute(case,state,w['ticks'][9:11],d+g*u,m.actor,True) for g in DOSES[:2]]
    W.O.load(a,state)
    return dict(case,**r,results=results)


class Credit:
    def __init__(self):
        self.score = np.array([0.,-.5,-1.])

    def action(self):
        return int(np.argmax(self.score))

    def lesson(self,paid):
        hit = np.asarray(paid,dtype=float)
        self.score += (hit-hit[0])*(2. if paid[0] else 1.)


def teach(rows):
    models = {key:Credit() for key in ROLES[3:]}
    prev = None
    for r in rows:
        if r['parent']!=prev:
            models['reset'] = Credit()
            prev = r['parent']
        y = r['paid']
        choices = list(range(3))+[v.action() for v in models.values()]
        yield dict(r,choices=choices,outcomes=[y[i] for i in choices])
        for role,m in models.items():
            if role=='locked' and r['parent']>=24:
                continue
            if role=='positive' and not y[0] or role=='negative' and y[0]:
                continue
            m.lesson(y)


def stats(rows):
    y = np.array([r['outcomes'] for r in rows],bool)
    first = np.array([r['first'] for r in rows],bool)
    return dict(n=len(rows),legal=y.sum(0).tolist(),gains=(y&~y[:,:1]).sum(0).tolist(),
                losses=(~y&y[:,:1]).sum(0).tolist(),opening=(~y&y[:,:1]&first[:,None]).sum(0).tolist())


def report():
    p = W.check()
    rows,files,cpu = [],{},0.
    for c in sorted(sum(p['jobs'],[]),key=lambda v:(v['parent'],v['point'])):
        f = ROOT/W.V.path(c).name
        a,b = _read(f),_read(T.ROOT/f.name)
        assert a['protocol']==_hash(PLAN) and a['source']==b['source']==c
        files[f.name] = _hash(f)
        cpu += a['cpu']
        for x,y in zip(a['rows'],b['rows'],strict=True):
            for k in ('leg','arrival','depth','role','change','radius'):
                assert x[k]==y[k]
            assert x['results'][0]==y['results'][0] and x['results'][1]['replayed']
            rows.append(dict(panel=c['panel'],parent=c['parent'],point=c['point'],leg=x['leg'],
                first=y['first'],lateral=y['lateral'],paid=[t['legal'] for t in x['results']+[y['results'][1]]]))
    rows = list(teach(rows))
    panels = {k:stats([r for r in rows if r['panel']==k]) for k in T.V.W.NAMES}
    held = stats([r for r in rows if r['parent']>=24])
    s = stats(rows)
    wins = s['legal']
    def advance(j):
        return (wins[j]>=wins[0]+7 and s['losses'][j]<=1 and not s['opening'][j]
                and sum(z['legal'][j]>z['legal'][0] for z in panels.values())>=2)
    learned = advance(-1) and wins[-1]>max(wins[4:7]) and held['legal'][-1]>=max(held['legal'][1:3])
    half = advance(1) and wins[1]>wins[2]
    print(s,held,half,learned)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,roles=ROLES,rows=rows,
        pooled=s,panels=panels,held=held,learned=learned,half=half,cpu=cpu))


if __name__=='__main__':
    arg = sys.argv[1]
    with patch.multiple(W,ROOT=ROOT,PLAN=PLAN,branch=branch),patch.object(W.P,'Motor',D.Motor):
        globals()[arg]() if arg in ('design','report') else W.run(int(arg))
