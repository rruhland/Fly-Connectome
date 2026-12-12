"""Localize when the teacher's movements matter on short-game mistakes."""
from pathlib import Path
from multiprocessing import get_context
from time import process_time
import sys
import numpy as np
from . import tt778_short_teacher as S, tt742_refresh_code as T
from .tt4_transfer_trial import _read,_write,_hash

C,U = S.L,T.U
ROOT = Path('artifacts/tt779_rescue_phase')
PLAN = ROOT/'protocol.json'
ROLES = ('carry','first5','first10','last10','both','compressed','half','quarter','mean_other')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = S.ROOT/'summary.json'
    assert _read(src)['results']['advance']
    files = [Path(f.__file__) for f in (C,S,T,T.P,T.Q,C.P,U.R)]
    files.extend([Path(__file__),T.BANK,U.E.F.CPP,C.P.H.MODEL,S.PLAN,src,C.PLAN,C.G.L.D.BANK])
    for i,h in enumerate(_read(src)['files']):
        f = S.ROOT/f'lesson-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Use every TT778 ordinary failure including failed teacher. Rehearse from '
        'cue with archived optical readings to +10 and feedback on propagated encoders. '
        'Compare original TT775 and first 5, first 10 or last 10 teacher drives, full '
        '20, cosine40, and mix both halves with half or quarter exact drive. Recompute '
        'ordinary TT754 correction on body at +10 before blends. Also shift both halves '
        'by mean successful demonstration residual excluding that game. Exact teacher '
        'drives are retrospective. No new teacher or selection on successful controls.',
        gate='Require >=10/14 original faults reproduced and >=9 exact teacher legal. '
        'Test earlier lessons only if first ten win >=3 net. Prefer coherent whole '
        'movement learning if both halves together exceed either by >=3. Require >=4 '
        'net at half strength to pursue partial shifts. No deployment claims.'))


def check():
    for f,d in _read(PLAN)['pins'].items():
        assert _hash(Path(f))==d


def drive(m,h):
    return np.vstack([m.policy.read(j,h[14+j]['x'])[0][j:j+1 if j<10 else 20] for j in range(11)])


def finish(m,d,x,body):
    return m.readout(C.P.Memory('frozen'),x,*body,d)[0]


def init():
    global motor
    U.init()
    motor = C.G.L.D.Field()


def prepare(h,d):
    def action(j,x,q,prev,ref):
        return motor.actor.act('optical',d[j],q,prev,ref,motor.limits)
    return U.R.prepare(U.T.grader,h,motor.limits,action)


def grades(body,suffix):
    return U.E.grade(U.T.grader,np.stack(suffix),motor.actor.gain,*body,motor.limits[0])


def trial(item):
    start = process_time()
    h,d,teacher,other = item
    compact = T.Q.decode(T.Q.code(teacher))[0]
    v = []
    for role in ROLES:
        w = dict(first10=1.,first5=1.,both=1.,compressed=1.,half=.5,quarter=.25).get(role,0.)
        s = dict(last10=1.,both=1.,compressed=1.,half=.5,quarter=.25).get(role,0.)
        target = compact if role=='compressed' else teacher
        pre = (1-w)*d[:10]+w*target[:10]
        if role=='first5':
            pre[5:] = d[5:10]
        if role=='mean_other':
            pre += other[:10]
        body = prepare(h,pre)
        ordinary = finish(motor,d[10:],h[-1]['x'],body)
        late = (1-s)*ordinary+s*target[10:]
        if role=='mean_other':
            late += other[10:]
        v.append(grades(body,[late])[0])
    return np.stack(v).tolist(),process_time()-start


def samples():
    m = C.G.L.D.Field()
    for i,r in enumerate(S.material()):
        c = r['case']
        if c['slow']:
            continue
        lesson = _read(S.ROOT/f'lesson-{i:02}.json.gz')
        assert lesson['case']==c
        h = r['history'][:25]
        assert lesson['history'][:15]==h[:15]
        d = drive(m,h)
        x = h[-1]['x']
        body = h[-1]['q'],h[-2]['q'],h[-1]['ref']
        exact = T.P.encode(lesson['history'][13:34],lesson['tape'][:20],m.actor.gain)
        diff = exact-np.vstack([d[:10],finish(m,d[10:],x,body)])
        yield dict(i=i,game=c['parent'],won=lesson['replay']['legal'],group=c['exposure']),h,d,exact,diff


def run():
    check()
    start = process_time()
    data = list(samples())
    tasks = [(h,d,s,np.mean([a[-1] for a in data if a[0]['game']!=r['game'] and a[0]['won']],axis=0))
             for r,h,d,s,_ in data]
    prep = process_time()-start
    U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=init) as pool:
        results = pool.map(trial,tasks,chunksize=1)
    rows = [dict(a[0],grades=b[0]) for a,b in zip(data,results,strict=True)]
    y = np.array([v['grades'] for v in rows])[:,:,1].astype(bool)
    assert len(y)==14
    w = y.sum(0)
    ok = w[0]<=4 and w[4]>=9
    summary = dict(wins=w.tolist(),gain=(y&~y[:,:1]).sum(0).tolist(),cost=(~y&y[:,:1]).sum(0).tolist(),
                   valid=bool(ok),early=bool(ok and w[2]>=w[0]+3),joint=bool(ok and w[4]>=max(w[2],w[3])+3),
                   partial=bool(ok and w[6]>=w[0]+4))
    print(ROLES,summary)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,roles=ROLES,stats=summary,
                                   prep=prep,cpu=sum(b[1] for b in results)))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
