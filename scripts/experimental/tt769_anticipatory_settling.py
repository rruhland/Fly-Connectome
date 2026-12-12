"""Diagnostic only. Does earlier arrival at the same preparatory reference help?"""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt766_continuous_drive as D
from .tt4_transfer_trial import _read,_write,_hash

U,P = D.U,D.P
ROOT = Path('artifacts/tt769_anticipatory_settling')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    D.check()
    files = [Path(__file__),Path(D.__file__),D.PLAN,P.H.MODEL,D.F.MODEL,Path(U.R.__file__),U.E.F.CPP]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Exploratory. All TT754/756 frozen approaches outside 29 cm at cue +6 with '
        '<=12.2 ticks left. Public body and ball. Rehearse from cue minus eight. Compare '
        'achieved recorded reference trajectory vs reaching the same final reference as '
        'early as permitted, yaw alone or all joints, and as late as possible for all. '
        'Grant future reference as a diagnostic target only. Use original TT754 active '
        'stroke with encoder feedback and vertical correction. TT670/656 nominal. Report '
        'baseline agreement and joint lag at onset separately. No live scores.',
        gate='Advance anticipation only for >=25% median lag reduction and >=3 net saved '
        'with <=1 loss and no net negative panel, better than late, original label '
        'agreement >=85%. Otherwise stop work on simply reaching the cue pose earlier.'))


def profiles(h,tape,limits):
    stride,lo,hi = limits
    initial = np.array(h[6]['ref'])
    final = np.array(h[14]['ref'])
    original = np.array(tape)
    assert original.shape==(8,6)
    travel = (final-initial)/stride
    early = np.sign(travel)*np.clip(abs(travel)-.8*np.arange(8)[:,None],0.,.8)
    yaw = original.copy()
    yaw[:,0] = early[:,0]
    out = np.stack([original,yaw,early,early[::-1]])
    ref = initial
    for v in out.transpose(1,0,2):
        ref = np.clip(ref+stride*v,lo,hi)
    assert np.max(abs(ref-final))<1.e-9
    return out


def inputs():
    for name,folder in D.SOURCES.items():
        for i in range(24):
            for j,pt in enumerate(_read(folder/f'frozen-{i:02}.json.gz')['points']):
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    x = w['ticks'][6]['x']
                    t = D.remaining(x)
                    if t<=12.2 and abs(x[0]+t*x[3]/60.)>.29:
                        yield name,[i,j,k],w['pre']+w['ticks'][:11],pt['actions'][w['t']-8:w['t']],c['legal']


def grade(m,h,u,drives):
    fast,g = U.E.D.T.fast,U.T.grader
    with patch.object(fast,'WARMUP',6):
        fast.load_state(g,h,6)
    e = g.engine
    stride,lo,hi = m.limits
    q,prev,ref = map(np.asarray,(h[6]['q'],h[5]['q'],h[6]['ref']))
    for j in range(6,24):
        if j==14:
            lag = np.linalg.norm((ref-q)[:5])
            velocity = np.linalg.norm((q-prev)[:5])
            error = np.linalg.norm((q-h[14]['q'])[:5])
        v = u[j-6] if j<14 else m.actor.act('optical',drives[j-14],q,prev,ref,m.limits)
        ref = np.clip(ref+stride*v,lo,hi)
        prev,q = q,U.R.propagate(e,ref)
        with patch.object(e,'propagate',lambda *_:None):
            y = h[j+1]['x']
            packet = None if y is None else fast.SimpleNamespace(time=(j+1)*e.twin.control_dt,bounced=False,
                                            advance=lambda _,x=np.array(y):(x[:3],x[3:]))
            e.observe(j+1,fast.SimpleNamespace(latest=packet),q,ref)
    assert e.sync()
    g.decision_tick = e.tick
    d = m.finish(h[-1]['x'],q,prev,ref,True)
    y = U.E.grade(g,d[None],m.actor.gain,q,prev,ref,stride)[0]
    return [*y.tolist(),lag,velocity,error]


def stats(rows):
    y = np.array([r['v'] for r in rows])
    paid = y[:,:,1].astype(bool)
    old = np.array([r['actual'] for r in rows])
    return dict(n=len(old),actual=int(old.sum()),agree=int((paid[:,0]==old).sum()),legal=paid.sum(0).tolist(),
        save=(~paid[:,:1]&paid).sum(0).tolist(),lost=(paid[:,:1]&~paid).sum(0).tolist(),
        lag=np.median(y[:,:,3],axis=0).tolist(),velocity=np.median(y[:,:,4],axis=0).tolist(),
        error=np.median(y[:,:,5],axis=0).tolist())


def run():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    D.check()
    U.E.F.compiled()
    U.init()
    start = process_time()
    m = D.Field()
    rows = []
    for name,key,h,tape,legal in inputs():
        drives = [m.policy.read(j,h[14+j]['x'])[0][j] for j in range(10)]
        v = [grade(m,h,a,drives) for a in profiles(h,tape,m.limits)]
        rows.append(dict(panel=name,key=key,actual=legal,v=v))
    a = stats(rows)
    s = {k:stats([r for r in rows if r['panel']==k]) for k in D.SOURCES}
    advance = [j for j in (1,2) if a['lag'][j]<=.75*a['lag'][0] and a['legal'][j]>=a['legal'][0]+3
               and a['lost'][j]<=1 and a['legal'][j]>a['legal'][3] and a['agree']>=.85*a['n']
               and all(r['legal'][j]>=r['legal'][0] for r in s.values())]
    print(a,advance)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=['original','yaw','early','late'],
        stats=a,panels=s,advance=advance,rows=rows,cpu=process_time()-start))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
