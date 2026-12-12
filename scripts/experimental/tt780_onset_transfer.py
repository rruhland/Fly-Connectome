"""Prequential onset imitation and whole-stroke residual transfer to lagging arms."""
from pathlib import Path
from multiprocessing import get_context
from time import process_time
import sys
import numpy as np
from . import tt779_rescue_phase as A
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

C,U,S = A.C,A.U,A.S
ROOT = Path('artifacts/tt780_onset_transfer')
PLAN = ROOT/'protocol.json'
ROLES = ('current','learn','half','residual')
PANELS = ('carry','closing')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    A.check()
    src = A.ROOT/'summary.json'
    assert _read(src)['stats']['partial']
    files = [Path(__file__),Path(A.__file__),A.PLAN,src,C.P.PLAN,C.P.ROOT/'summary.json',
             C.ROOT/'summary.json',S.ROOT/'summary.json']
    for i in range(24):
        files += [C.path('carry',i),C.resolve('carry',i)[0],C.P.ROOT/f'frozen-{i:02}.json.gz']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='All ordinary approaches with onset norm of first five encoder minus reference '
        'angles >.15 rad. At cue apply scalar gain to first two bounded joint rates then '
        'resume full TT775 rolling control, with original TT754 correction on the propagated '
        'body. Fit scalar using reference increments from each earlier TT778 successful '
        'teacher rescue against actual TT775. Ridge .04 to identity. Compare fixed half '
        'speed and additive mean whole-stroke residual learned from the same earlier '
        'teacher rescues. Each game scored before its lesson. After TT775 assess frozen '
        'on TT754 ordinary except TT768 slow trigger. Both historical panels. Lag threshold '
        'and scalar proxy from inspection of TT775. Rehearse archived camera, TT670/656. '
        'No assignment, privilege, awards or training teacher in action computation.',
        gate='Consider learned gain or mean shift for native verification if >=3 pooled '
        'net, <=2 losses, positive net on both, no opening losses, >=2 actual faults '
        'recovered from modeled faults, original agreement >=85% and beats half speed. '
        'If fixed half passes same quality and beats both learners, investigate motor only.'))


def update(i):
    lesson = _read(S.ROOT/f'lesson-{i:02}.json.gz')
    c = lesson['case']
    assert lesson['replay']['legal'] and not c['slow']
    pt = _read(Path(c['origin']))['points'][c['point']]
    w = pt['windows'][c['leg']]
    assert lesson['history'][14]==w['ticks'][0]
    def rates(h):
        return np.diff([r['ref'][:5] for r in h[:3]],axis=0)
    return rates(w['ticks']),rates(lesson['history'][14:])


def lag(v):
    return float(np.linalg.norm(np.subtract(v['q'][:5],v['ref'][:5])))


def examples():
    m = C.G.L.D.Field()
    book = {v['game']:(v['i'],d) for v,_,_,_,d in A.samples() if v['won']}
    n = den = .04
    count = 0
    residual = np.zeros((20,5))
    prior_ids = set()
    for panel in PANELS:
        for i in range(24):
            if panel=='carry':
                g = C.resolve('carry',i)[1]
            else:
                g = _read(C.P.ROOT/f'frozen-{i:02}.json.gz')
            for j,p in enumerate(g['points']):
                for k,(w,v) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    if v['eligibility'].get('slow') or (panel=='closing' and C.G.L.trigger(w['ticks'][6]['x'])):
                        continue
                    h = w['pre']+w['ticks'][:11]
                    q = lag(h[14])
                    if q<=.15:
                        continue
                    assert digest_json(h[:15]) not in prior_ids
                    r = dict(panel=panel,game=i,j=j,k=k,first=k==0 and not p['opening_count'],
                             paid=v['legal'],lag=q,gain=n/den,seen=count)
                    yield r,(h,A.drive(m,h),n/den,residual/max(count,1))
            if panel=='carry' and i in book:
                lesson,d = book[i]
                a,b = update(lesson)
                n += float((a*b).sum())
                den += float((a*a).sum())
                residual += d
                count += 1
                lesson_data = _read(S.ROOT/f'lesson-{lesson:02}.json.gz')
                prior_ids.add(digest_json(lesson_data['history'][:15]))


def grade(item):
    h,d,g,residual = item
    start = process_time()
    m = A.motor
    y = []
    for role in ROLES:
        factor = g if role=='learn' else .5 if role=='half' else 1.
        delta = residual if role=='residual' else np.zeros_like(residual)
        def command(j,x,q,prev,ref):
            u = m.actor.act('optical',d[j]+delta[j],q,prev,ref,m.limits)
            return u*factor if j<2 else u
        body = U.R.prepare(U.T.grader,h,m.limits,command)
        last = A.finish(m,d[10:],h[-1]['x'],body)+delta[10:]
        y.append(A.grades(body,[last])[0])
    return np.stack(y).tolist(),process_time()-start


def stats(rows):
    y = np.array([r['grades'] for r in rows])[:,:,1].astype(bool)
    actual = np.array([r['paid'] for r in rows])
    first = np.array([r['first'] for r in rows])
    gain = y&~y[:,:1]
    loss = ~y&y[:,:1]
    return dict(n=len(rows),wins=y.sum(0).tolist(),gain=gain.sum(0).tolist(),loss=loss.sum(0).tolist(),
                native_fault_gains=gain[~actual].sum(0).tolist(),opening_losses=loss[first].sum(0).tolist(),
                actual=int(sum(actual)),agree=int(sum(actual==y[:,0])))


def run():
    A.check()
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    start = process_time()
    items = list(examples())
    rows = [r for r,t in items]
    prep = process_time()-start
    U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=A.init) as pool:
        results = pool.map(grade,[t for r,t in items],chunksize=2)
    for r,(v,cpu) in zip(rows,results,strict=True):
        r['grades'] = v
    panels = {k:stats([r for r in rows if r['panel']==k]) for k in PANELS}
    z = stats(rows)
    advance = []
    for j in range(1,4):
        rival = max(z['wins'][1],z['wins'][3]) if j==2 else z['wins'][2]
        if (z['wins'][j]>rival and z['gain'][j]-z['loss'][j]>=3 and z['loss'][j]<=2
            and not z['opening_losses'][j] and z['native_fault_gains'][j]>=2 and z['agree']>=.85*z['n']
            and all(s['wins'][j]>s['wins'][0] for s in panels.values())):
            advance.append(ROLES[j])
    print(panels,z,advance,rows[-1]['gain'])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,rows=rows,panels=panels,overall=z,
                                   advance=advance,cpu=sum(t for _,t in results),prep=prep))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
