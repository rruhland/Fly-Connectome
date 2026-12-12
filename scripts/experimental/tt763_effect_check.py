"""Does a calibrated placement predictor explain the effect of changing an action?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt762_visual_consequence as K
from .tt4_transfer_trial import _read,_write,_hash

G,W,X = K.G,K.G.W,K.G.X
ROOT = Path('artifacts/tt763_effect_check')
PLAN = ROOT/'protocol.json'
REF = np.array([0.,.75])


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(K.__file__),K.PLAN,K.ROOT/'summary.json',G.ROOT/'summary.json',
             X.PLAN,X.ROOT/'summary.json',W.PLAN]
    for src,h in _read(X.ROOT/'summary.json')['files'].items():
        f = X.ROOT/src
        assert _hash(f)==h
        files.append(f)
    for r in _read(G.ROOT/'summary.json')['rows'][:12]:
        f = G.path(r['case'])
        assert r['case']['name']=='closing' and _hash(f)==r['file']
        files.append(f)
    assert _read(K.ROOT/'summary.json')['stats']['advance']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Fit TT762 to TT761 closing only. Use signed native arms in TT759 (different '
        'roster), without refitting. Read unchanged and full correction camera/body histories '
        'up to +10, substitute only the signed drive for forecast. For speed reductions with '
        'two legal landings compare signed depth predicted vs measured. Native outcomes '
        'previously examined. Separate test on all TT756 legal receipts for absolute depth '
        'and discrimination of short landings y<.38. No candidate evaluation in live play.',
        gate='Use for effect learning only if >=75% sign agreement and >=20% lower mean '
        'absolute error vs predicting no change, minimum 6 pairs. For preemptive warning '
        'seek >=4x base rate of short receipts in lowest predicted depth decile.'))


class Signed(G.Motor):
    sign = 1

    def readout(self,memory,x,q,prev,ref,d):
        b,e = K.P.Motor.readout(self,memory,x,q,prev,ref,d)
        if self.sign and W.flagged(x):
            _,u = W.response(self,*W.feature(self,x,q,prev,ref,b))
            if u is not None:
                b = b+self.sign*u
        return b,e


def run():
    start = process_time()
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    assert all(_hash(Path(f))==v for f,v in _read(X.PLAN)['pins'].items())
    m = Signed()
    model = K.Learner()
    n = 0
    for r in _read(G.ROOT/'summary.json')['rows'][:12]:
        for pt in _read(G.path(r['case']))['points']:
            for w in pt['windows']:
                y = K.target(w.get('outgoing',[]))
                if y is not None:
                    model.update(K.features(m,w)[1],y-REF)
                    n += 1
    assert n==_read(K.ROOT/'summary.json')['stats']['A']['n']
    pairs = []
    for f in _read(X.ROOT/'summary.json')['files']:
        z = _read(X.ROOT/f)
        c = z['source']
        pt = _read(Path(c['file']))['points'][c['point']]
        for v in z['rows']:
            k = v['leg']
            obs = v['results']
            y = [o['landing'][:2] if o['legal'] else None for o in obs]
            pred = []
            for sign in (0,1,-1):
                m.sign = sign
                x = K.features(m,pt['windows'][k])[1]
                pred.append((REF+model.predict(x)).tolist())
            pairs.append(dict(key=[c['parent'],c['point'],k],role=v['role'],actual=y,predicted=pred))
    delta = np.array([[r[k][1][1]-r[k][0][1] for k in ('actual','predicted')] for r in pairs
                      if r['role']=='brake' and all(r['actual'][:2])])
    actual,pred = delta.T
    mae,base = np.mean(abs(pred-actual)),np.mean(abs(actual))
    hit = int(sum(pred*actual>0))
    brief = dict(n=len(delta),sign=hit,mae=mae,base=base,
                 advance=bool(len(delta)>=6 and hit>=.75*len(delta) and mae<=.8*base))
    m.sign = 0
    data = []
    for i,h in enumerate(_read(G.B.ROOT/'summary.json')['results']['frozen']['files']):
        f = G.B.ROOT/f'frozen-{i:02}.json.gz'
        assert _hash(f)==h
        for j,pt in enumerate(_read(f)['points']):
            land = [e['location'][:2] for e in pt['events'] if e['kind']=='legal_return' and e['side']==1][1:]
            for k,y in enumerate(land):
                x = K.features(m,pt['windows'][k])[1]
                data.append(dict(key=[i,j,k],actual=y,predicted=(REF+model.predict(x)).tolist()))
    y,a = [np.array([v[k][1] for v in data]) for k in ('actual','predicted')]
    short = y<.38
    flags = np.argsort(a)[:round(len(a)*.1)]
    s = dict(n=len(y),short=int(short.sum()),flags=len(flags),found=int(short[flags].sum()),
             mae=np.mean(abs(a-y)),advance=bool(short[flags].mean()>=4*short.mean()))
    print(brief,s)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),pairs=pairs,effect=brief,short=s,
        landings=data,cpu=process_time()-start))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
