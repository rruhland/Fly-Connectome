"""Can a local optical-to-drive map move impact away from the blade edge?"""
from pathlib import Path
from time import process_time
from multiprocessing import get_context
import sys
import numpy as np
from . import tt781_induced_flights as V, tt758_wide_response as W
from .tt4_transfer_trial import _read,_write,_hash

A,T,C,U = V.A,V.T,V.C,V.U
ROOT = Path('artifacts/tt782_optical_displacement')
PLAN = ROOT/'protocol.json'
ROLES = ('unchanged','direct','opposite','late')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    A.check()
    files = [Path(f.__file__) for f in (A,T,W,C,C.P,C.P.H,C.P.H.C)]
    files.extend([Path(__file__),A.PLAN,V.D.PLAN,T.BANK,C.ROOT/'summary.json',
                  V.ROOT/'summary.json',C.P.H.MODEL])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Test the derivative of the existing TT742 locally fitted affine map rather '
        'than adding more demonstrations. At cue +8, ordinary stroke only, predict signed '
        'tangential offset in the tentative uncorrected drive via TT691. If >=65 mm radius '
        'and crossing before end of ten-tick forecast, ask for a position displacement '
        'of 30 mm toward the ball. Keep neighbor weights fixed. Apply local drive slopes '
        'at +8,+9,+10. Use true ball observation at +10 for normal TT754 height response. '
        'Opposite sign and late-only comparisons. All non-slow TT775 and historical TT754 '
        'ordinary excluding TT768 slow trigger. Public histories and actual commands until +8. '
        'Nominal TT670/656 after. No privileged contact observations in the actor. '
        'Threshold informed by TT777 and TT778 failure census.',
        gate='Advance direct for >=4 net, <=2 losses, no opening losses, positive each panel, '
        '>=3 saved original physical faults among gains, better than late and opposite by >=2. '
        'Actual baseline agreement >=85%. Otherwise stop local camera shifts.'))


def warning(m,x,q,prev,ref,drive):
    t,path,off,_ = W.feature(m,x,q,prev,ref,drive[8:18])
    r = np.linalg.norm(off)
    if t<10. and r>=.065:
        return .03*off/r


def slope(model,j,x,delta):
    # The fitted intercept is TT742. Compute the finite change on this same
    # affine chart. Do not change neighbors or evaluate another movement.
    b = model.policy[j]
    k = T.L.key(x)
    d,ids = b.tree.query(k,k=80)
    z = np.column_stack([np.ones(len(ids)),b.x[ids]-k])
    w = 1./np.maximum(d,.12)**2
    a = z.T*(w/w.sum())
    beta = np.linalg.solve(a@z+np.diag([0.]+[.025]*len(k)),a@b.y[ids,:40])
    step = T.L.key(np.array(x)+np.r_[delta,np.zeros(3)])-k
    return T.Q.decode(step@beta[1:])[0]


def tasks():
    m = C.G.L.D.Field()
    for panel in V.D.PANELS:
        for i in range(24):
            game = C.resolve('carry',i)[1] if panel=='carry' else _read(C.P.ROOT/f'frozen-{i:02}.json.gz')
            for j,p in enumerate(game['points']):
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    if c['eligibility'].get('slow') or (panel=='closing' and C.G.L.trigger(w['ticks'][6]['x'])):
                        continue
                    h = w['pre']+w['ticks'][:11]
                    b = h[22]
                    d = m.policy.read(8,b['x'])[0]
                    shift = warning(m,b['x'],b['q'],h[21]['q'],b['ref'],d)
                    if shift is None:
                        continue
                    r = dict(panel=panel,game=i,j=j,k=k,paid=c['legal'],first=not k and not p['opening_count'],
                             shift=shift.tolist())
                    base = A.drive(m,h)
                    change = np.zeros_like(base)
                    for t in (8,9,10):
                        end = t+1 if t<10 else 20
                        change[t:end] = slope(m.policy,t,h[14+t]['x'],shift)[t:end]
                    y = np.stack([base,base+change,base-change,base+change])
                    y[-1,:10] = base[:10]
                    yield r,(h,y,p['actions'][w['t']:w['t']+8])


def trial(item):
    h,y,tape = item
    start = process_time()
    m = A.motor
    out = []
    for d in y:
        def action(j,x,q,prev,ref):
            if j<8:
                return np.array(tape[j])
            return m.actor.act('optical',d[j],q,prev,ref,m.limits)
        body = U.R.prepare(U.T.grader,h,m.limits,action)
        late = A.finish(m,d[10:],h[-1]['x'],body)
        out.append(A.grades(body,[late])[0])
    return np.stack(out).tolist(),process_time()-start


def run():
    for f in (PLAN,V.D.PLAN):
        assert all(_hash(Path(k))==h for k,h in _read(f)['pins'].items())
    start = process_time()
    items = list(tasks())
    prep = process_time()-start
    U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=A.init) as pool:
        jobs = pool.map(trial,[v for r,v in items],chunksize=2)
    rows = [dict(r,grades=g) for (r,v),(g,t) in zip(items,jobs,strict=True)]
    panels = {k:V.D.stats([r for r in rows if r['panel']==k]) for k in V.D.PANELS}
    z = V.D.stats(rows)
    w = z['wins']
    ok = (w[1]>=w[0]+4 and z['loss'][1]<=2 and not z['opening_losses'][1]
          and all(s['wins'][1]>s['wins'][0] for s in panels.values())
          and z['native_fault_gains'][1]>=3 and w[1]>=max(w[2:])+2 and z['agree']>=.85*z['n'])
    print(panels,z,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,panels=panels,overall=z,rows=rows,
                                   advance=ok,prep=prep,cpu=sum(t for g,t in jobs)))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
