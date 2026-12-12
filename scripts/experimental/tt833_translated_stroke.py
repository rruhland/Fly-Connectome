"""Teach a vertical translation of the entire moving strike from measured demonstrations."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt830_low_sighting as L, tt807_achieved_offset as P
from .tt4_transfer_trial import _read,_write,_hash

T,E,U = P.T,P.E,P.U
D = L.V.R.D
ROOT = Path('artifacts/tt833_translated_stroke')
PLAN = ROOT/'protocol.json'
BANK = ROOT/'translation.npz'
ROLES = ('original','translate','optical_only','body_only')
DZ = .05
CUT = 1.02


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (L,L.V.W,P,P.J,D,D.C,E,E.A,T,T.Q,T.L,U.R,U.E)]
    files += [Path(__file__),L.PLAN,L.ROOT/'rows.json.gz',T.BANK,U.E.F.CPP,E.H.MODEL,E.H.C.O.MAP]
    files.extend(Path(v['file']) for v in T.M.F.check()['games'])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT830 physical projection at +6 <1.02 m. Threshold chosen with '
        'knowledge of outcomes. Exclude active slow movements. For all 960 TT742 '
        'demos learn drive shift lowering paddle 5 cm around visual arrival '
        'using encoder motion, learned paddle map and TT798 impulse response. '
        'Query original policy 5 cm higher on ticks 6 through 10, apply the '
        'corresponding learned drive shift and use ordinary TT806 finish on '
        'true observation. Compare each part individually. No geometry solve for '
        'the translation at test time. Recorded camera, propagated body from '
        'cue, nominal TT670 grading only. Include all eligible shots through fault.',
        gate='For joint translation require baseline >=80% agreement, >=5 net '
        'gains, <=2 losses, zero opening losses, >=2 lateral fixes and positive '
        'net on two panels. Require better than both parts separately. Otherwise '
        'stop this transplantation.'))


def transform(mapper,op,h,t):
    x = h[t]['x']
    crossing = int(np.clip(np.rint(L.view(x)[0]),2,8))
    q = np.array([h[t+i]['q'][:5] for i in range(crossing-2,crossing+3)])
    eye = .001*np.eye(5)
    y = mapper.predict((q[:,None]+np.vstack([eye,-eye])).reshape(-1,5)).reshape(5,10,6)
    jac = ((y[:,:5]-y[:,5:])/.002).transpose(0,2,1)
    # Hold the displacement through contact, including the timing uncertainty.
    a = jac@op[2+crossing:7+crossing]
    a[:,3:]*=.18
    mat = a.reshape(-1,70)
    target = np.tile([0.,0.,-DZ,0.,0.,0.],5)
    u = mat.T@np.linalg.solve(mat@mat.T+.004**2*np.eye(30),target)
    return u.reshape(14,5),float(np.mean((mat@u).reshape(5,6)[:,2]))


def fit(m):
    op = E.impulse(m)
    rows = []
    for g in T.M.F.check()['games']:
        for h,t,*_ in T.M.F.D.E.T.examples(g):
            rows.append(transform(m.mapper,op,h,t))
    y,z = map(np.stack,zip(*rows,strict=True))
    assert y.shape==(960,14,5)
    np.savez_compressed(BANK,delta=y,estimate=z)
    print(np.quantile(z,[0,.5,1]),np.quantile(abs(y),[.5,.9,.99,1]),flush=True)


class Translated:
    def __init__(self):
        with np.load(BANK) as z:
            delta = z['delta']
        with np.load(T.BANK) as z:
            y = np.c_[T.Q.code(z['drives']),delta.reshape(len(delta),70)]
            self.models = {j:P.J.Prior(z['x'][:,j],y) for j in range(6,11)}

    def movement(self,j,x,role):
        pos = np.array(x)
        if role!='body_only':
            pos[2] += DZ
        value = self.models[j].predict(T.L.key(pos))
        d = T.Q.decode(value[:40])[0][6:]
        if role!='optical_only':
            d += value[40:].reshape(14,5)
        return d


def cases(m,move):
    sources = _read(L.PLAN)['sources']
    for v in _read(L.ROOT/'rows.json.gz'):
        if v['pred'][2] is None or v['pred'][2][0]>=CUT:
            continue
        p = _read(Path(sources[v['panel']][v['i']]))['points'][v['j']]
        k = v['k']
        if (p['credit'][k]['eligibility'] or {}).get('slow'):
            continue
        w = p['windows'][k]
        h = w['pre']+w['ticks'][:11]
        assert len(h)==25 and L.view(h[20]['x'])[2]<CUT
        d = E.A.drive(m,h)
        scores = [P.grade(m,h,d)]
        for role in ROLES[1:]:
            a = d.copy()
            for j in range(6,11):
                u = move.movement(j,h[14+j]['x'],role)
                a[j:] = u[j-6:]
            scores.append(P.grade(m,h,a))
        yield dict(panel=v['panel'],i=v['i'],j=v['j'],k=k,first=v['first'],paid=v['paid'],
                   lateral=p['card']['exposure']=='lateral',grades=scores)


def run():
    for f in (PLAN,L.PLAN):
        assert all(_hash(Path(k))==h for k,h in _read(f)['pins'].items())
    start = process_time()
    m = D.Motor()
    fit(m)
    move = Translated()
    prep = process_time()-start
    U.E.F.compiled()
    U.init()
    rows = list(cases(m,move))
    s = P.R.stats(rows)
    panels = [P.R.stats([v for v in rows if v['panel']==j]) for j in range(4)]
    w = s['legal']
    ok = (s['agree']>=.8*s['n'] and w[1]>=w[0]+5 and w[1]>max(w[2:]) and
          s['lost'][1]<=2 and not s['opening'][1] and s['lateral'][1]>=2 and
          sum(v['legal'][1]>v['legal'][0] for v in panels)>=2)
    print(s,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),bank=_hash(BANK),rows=rows,roles=ROLES,
        pooled=s,panels=panels,advance=ok,prep=prep,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
