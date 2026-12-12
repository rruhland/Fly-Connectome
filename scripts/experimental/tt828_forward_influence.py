"""Evaluate local forward motor influence with feedback and reference limits."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt819_practice_magnitude as D, tt689_motor_identification as H
from .tt4_transfer_trial import _read,_write,_hash

T = D.T
ROOT = Path('artifacts/tt828_forward_influence')
PLAN = ROOT/'protocol.json'
ROLES = ('fixed','clipped','local')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (D,T,H,H.B,T.B.H,T.B.H.C)]
    files += [Path(__file__),D.PLAN,T.PLAN,T.B.H.MODEL,T.B.H.C.S.MODEL]
    for root in (D.ROOT,T.ROOT):
        files.append(root/'summary.json')
        files.extend(root/k for k in _read(root/'summary.json')['files'])
    files.extend(Path(v['file']) for v in sum(_read(D.PLAN)['jobs'],[]))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Astra independent idea. TT818 rescues have less command saturation '
        'than spoiled wins in the first five controls. Use TT818 and TT819 '
        'actual native signed tapes. Predict difference from original in first five '
        'issued commands (before later departures) using local forward influence '
        'of previous commands through the TT691 nonlinear body, TT655 encoder '
        'feedback, rate and reference clipping. Use final clipping on each predicted '
        'command in all conditions. Compare to fixed TT750 unsaturated linear '
        'influence, and linear with limits. Evaluate original, +/- full and half. '
        'Held TT783/786/811 historical panels. No policy or confidence tuning.',
        gate='Require >=20% less paired command RMS than fixed after TT775, '
        'improvement also on original faults and better than clipped linear. '
        'Check linearization against central differences only in diagnostics. '
        'Stop local influence before any native intervention if gate fails.'))


def gradient(s,u,model):
    a,b,w = model
    x = np.r_[s,u]/H.SCALE
    z = np.tanh(x@a+b)
    # Rows are input directions. Constant features have zero rate of change.
    return (w[1:21]+(a*(1.-z*z))@w[21:])/H.SCALE[:,None]


def influence(m,s,d,linear,role):
    stride,lo,hi = [v[:5] for v in m.limits]
    q = [np.zeros((5,50))]
    z = np.zeros((15,50))
    output,raw = [],[]
    for j in range(10):
        rate = d[j]-m.actor.gain@s
        ref = s[:5]+s[10:]
        target = ref+stride*np.clip(rate,-.8,.8)
        u = np.clip(target,lo,hi)-ref
        v = np.eye(50)[5*j:5*j+5]-m.actor.gain@z
        output.append(v)
        raw.append(rate)
        du = stride[:,None]*v
        if role!='fixed':
            du *= (abs(rate)<.8)[:,None]
            blocked = (target<=lo)|(target>=hi)
            du[blocked] = -(z[:5]+z[10:])[blocked]
        w = gradient(s,u,m.motor) if role=='local' else linear
        dy = w.T@np.vstack([z,du])
        z = np.vstack([z[:5]+dy,dy,z[10:]+du-dy])
        q.append(z[:5])
        s = H.step(s[None],u[None],m.motor)[0]
    return np.stack(q),np.stack(output),np.stack(raw)


def cases():
    m = T.D.Motor()
    with np.load(T.B.H.MODEL) as z:
        linear = z['w']
    for c in sum(_read(D.PLAN)['jobs'],[]):
        name = T.W.V.path(c).name
        a,b = [_read(root/name) for root in (T.ROOT,D.ROOT)]
        assert a['source']==b['source']==c
        point = _read(Path(c['file']))['points'][c['point']]
        for v,r in zip(a['rows'],b['rows'],strict=True):
            k = v['leg']
            assert r['leg']==k and r['results'][0]==v['results'][0]
            w = point['windows'][k]
            d,e,u,note = T.decode(m,w)
            x,y = w['ticks'][9:11]
            s = H.B.body(y['q'],x['q'],y['ref'])
            outputs = v['results']+r['results'][1:]
            observed = np.stack([np.array(v['tape'])[:5,:5] for v in outputs])
            truth = observed[1:]-observed[0]
            errors = []
            for role in ROLES:
                path,dr,raw = influence(m,s,d,linear,role)
                if role=='fixed':
                    np.testing.assert_allclose(path,m.impulse,atol=1.e-12)
                delta = np.array([1.,-1.,.5])[:,None,None]*(dr[:5]@u.ravel())
                expected = np.clip(raw[:5]+delta,-.8,.8)-np.clip(raw[:5],-.8,.8)
                errors.append(np.mean((expected-truth)**2,axis=(1,2)).tolist())
            yield dict(panel=c['panel'],i=c['i'],j=c['point'],k=k,paid=outputs[0]['legal'],
                full=outputs[1]['legal'],squared=errors,saturation=int(sum(abs(observed[0].ravel())>=.8)))


def stats(rows):
    z = np.array([v['squared'] for v in rows])
    return dict(n=len(rows),rms=np.sqrt(z.mean((0,2))).tolist(),by_action=np.sqrt(z.mean(0)).tolist(),
                clipped=sum(v['saturation'] for v in rows))


def run():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    start = process_time()
    rows = list(cases())
    held = [r for r in rows if r['panel']!='TT775']
    s = stats(held)
    faults = stats([r for r in held if not r['paid']])
    x,y,z = s['rms']
    ok = z<=.8*x and z<y and faults['rms'][2]<faults['rms'][0]
    print(s,faults,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,rows=rows,
            held=s,faults=faults,advance=ok,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
