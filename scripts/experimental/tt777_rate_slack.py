"""Test a rate-space vertical repair after the feedback drive reaches its bounds."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.optimize import lsq_linear
from . import tt771_residual_library as L, tt775_online_clock as C
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

P,U,B = C.P,L.U,C.P.M.F.B
ROOT = Path('artifacts/tt777_rate_slack')
PLAN = ROOT/'protocol.json'
ROLES = ('current','drive','rate','opposite')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    L.check()
    files = [Path(v.__file__) for v in (L,P,P.H,P.L,P.H.C,C,B)]
    files.extend([Path(__file__),L.PLAN,L.ROOT/'summary.json',P.H.MODEL,C.PLAN,C.ROOT/'summary.json',
                  U.E.F.CPP])
    for i in range(24):
        files.extend([C.path('carry',i),C.resolve('carry',i)[0],C.source('field',i),
                      P.ROOT/f'frozen-{i:02}.json.gz'])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Normal movement at cue +10 in TT775 and TT771 (TT754 excluding slow and '
        'TT768 excluding field). Deduplicate identical public windows before grading. '
        'After TT754 height response, require forecast signed tangential vertical offset '
        'at or below -65 mm. Threshold chosen inspecting these historical results. Request '
        'a further 25 mm in-plane downward translation preserving face normal. Compare '
        'original, extra TT752 drive-space response, direct rate-space response bounded '
        'by available actuator headroom plus matched reversed objective. Map rates back '
        'to feedback-compatible drives using TT750 learned body dynamics. Rehearse only '
        'under TT656. No outcomes used for movement calculation. No physical claim.',
        gate='Advance rate response on >=3 net nominal repairs, <=1 loss, positive net on '
        'TT775, >=2 actual TT775 sub-30 faults becoming modeled wins from modeled faults, '
        '>=1 more pooled win than drive and >=2 more than reverse. Require >=75% original '
        'agreement. No variations on failure.'))


def operator(m,d,q,prev,ref,path):
    # Unknowns are changes in realized rate, so body feedback is added back
    # to the drive when converting the solution to actor input.
    stride = m.limits[0][:5]
    gain = m.actor.gain
    with np.load(P.H.MODEL) as z:
        a,b = B.dynamics(z['w'])
    b = b*stride
    jac = np.zeros((15,50))
    out,comp,base = [jac[:5]],[],[]
    for j,v in enumerate(d):
        s = B.body(path[j],path[j-1] if j else prev,ref)
        raw = v-gain@s
        rate = np.clip(raw,-.8,.8)
        base.append(rate)
        ref = np.clip(ref[:5]+stride*rate,m.limits[1][:5],m.limits[2][:5])
        select = np.eye(50)[j*5:j*5+5]
        comp.append(select+gain@jac)
        jac = a@jac+b@select
        out.append(jac[:5])
    np.testing.assert_allclose(q[:5],path[0])
    return np.stack(out),np.vstack(comp),np.array(base)


def repair(m,d,q,prev,ref,t,path):
    from types import SimpleNamespace
    closed,rhs = P.L.system(m,t,path)
    extra = P.L.bounded(closed,rhs).reshape(10,5)
    impulse,comp,base = operator(m,d,q,prev,ref,path)
    proxy = SimpleNamespace(mapper=m.mapper,impulse=impulse)
    mat,b = P.L.system(proxy,t,path)
    np.testing.assert_allclose(closed@comp,mat,atol=1.e-10)
    lo = np.maximum(-.8,-.8-base.ravel())
    hi = np.minimum(.8,.8-base.ravel())
    def change(sign):
        result = lsq_linear(np.vstack([mat,.003*np.eye(50)]),np.r_[sign*b,np.zeros(50)],
                            bounds=(lo,hi),method='bvls')
        assert result.success
        # Align around clipped nominal rates, including saturated components.
        raw = []
        for j in range(10):
            state = B.body(path[j],path[j-1] if j else prev,nominal[j])
            raw.append(d[j]-m.actor.gain@state)
        return d+base-np.array(raw)+(comp@result.x).reshape(10,5)
    nominal = [ref[:5]]
    for v in base:
        nominal.append(np.clip(nominal[-1]+m.limits[0][:5]*v,m.limits[1][:5],m.limits[2][:5]))
    return np.stack([d,d+extra,change(1),change(-1)]),int(np.sum(abs(base)>=.8))


def sources():
    for panel in ('carry','closing','field'):
        for i in range(24):
            g = (_read(P.ROOT/f'frozen-{i:02}.json.gz') if panel=='closing' else C.resolve(panel,i)[1])
            for j,pt in enumerate(g['points']):
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    if c['eligibility'].get('slow') or (panel=='closing' and C.G.L.trigger(w['ticks'][6]['x'])):
                        continue
                    yield panel,[i,j,k],g['returns'],c['legal'],w


def study(rows):
    y = np.array([[bool(s[1]) for s in r['grades']] for r in rows])
    legal = np.array([r['paid'] for r in rows])
    short = np.array([r['score']<30 for r in rows])
    gain = y&~y[:,0:1]
    return dict(n=len(rows),actual=int(sum(legal)),agree=int(sum(y[:,0]==legal)),wins=y.sum(0).tolist(),
                gains=gain.sum(0).tolist(),losses=(~y&y[:,0:1]).sum(0).tolist(),
                short=gain[short&~legal].sum(0).tolist(),
                median_sat=float(np.median([r['saturated'] for r in rows])),
                median_lift=np.median([r['lift'] for r in rows],axis=0).tolist())


def run():
    assert all(_hash(Path(f))==d for f,d in _read(PLAN)['pins'].items())
    U.E.F.compiled()
    U.init()
    start = process_time()
    m = C.G.L.D.Field()
    cache,rows = {},[]
    for panel,key,score,paid,w in sources():
        h = w['pre']+w['ticks'][:11]
        uid = digest_json(h)
        if uid not in cache:
            a,z = h[-2:]
            x = z['x']
            args = [np.asarray(v) for v in [z['q'],a['q'],z['ref']]]
            d,e = m.readout(P.Memory('frozen'),x,*args,m.policy.read(10,x)[0][10:])
            v,t,path = m.predict(x,*args,d)
            cache[uid] = None
            if v<=-.065:
                drives,sat = repair(m,d,*args,t,path)
                lifts = [1000*(m.predict(x,*args,u)[0]-v) for u in drives]
                grades,_ = L.grade((h,drives))
                cache[uid] = dict(uid=uid,paid=paid,offset=v,saturated=sat,t=t,lift=lifts,grades=grades)
        if cache[uid]:
            assert paid==cache[uid]['paid']
            rows.append(dict(cache[uid],panel=panel,key=key,score=score))
    panels = {p:study([r for r in rows if r['panel']==p]) for p in ('carry','closing','field')}
    unique = {}
    for r in rows:
        unique.setdefault(r['uid'],r)
    s = study(list(unique.values()))
    c = panels['carry']
    y = s['wins']
    ok = (y[2]>=y[0]+3 and s['losses'][2]<=1 and c['wins'][2]>c['wins'][0] and c['short'][2]>=2
          and y[2]>y[1] and y[2]>=y[3]+2 and s['agree']>=.75*s['n'])
    print(panels,s,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,rows=rows,panels=panels,distinct=s,
                                   advance=ok,cpu=process_time()-start))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
