"""Learn an optical movement field from all incoming instants instead of a shared onset."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt765_slow_teacher as J, tt736_phase_field as Q, tt754_tolerance_course as P
from .tt4_transfer_trial import _read,_write,_hash

F,U = P.M.F,P.L.U
ROOT = Path('artifacts/tt766_continuous_drive')
PLAN = ROOT/'protocol.json'
BANK = ROOT/'field.npz'
SOURCES = {'closing':P.ROOT,'replication':J.F.ROOT}


def remaining(x):
    return 60*(-1.53-x[1])/x[4]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    games = F.check()['games']
    files = [Path(__file__),Path(P.__file__),Path(Q.__file__),Path(F.__file__),Path(U.R.__file__),
             F.PLAN,F.MODEL,P.H.MODEL,U.E.F.CPP,*[Path(g['file']) for g in games]]
    for folder in SOURCES.values():
        src = folder/'summary.json'
        files.extend([src,folder/'protocol.json'])
        for i,digest in enumerate(_read(src)['results']['frozen']['files']):
            f = folder/f'frozen-{i:02}.json.gz'
            assert _hash(f)==digest
            files.append(f)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='All 960 old successful TT476 movements. Learn the next ten encoder feedback '
        'drives from each incoming view starting at +3, with no clock coordinate. Read '
        'using all phases jointly with TT736 crossing coordinates. Historical TT754 and '
        'TT756, every receipt with >12.2 ticks projected at +6 (chosen after inspecting '
        'timing). Begin from public state +6 and update movement every tick until <=6.5 '
        'projected ticks left or +20. Finish with the new field and same TT754 correction. '
        'Control retains original preparation until +10 and waits, using the same field '
        'only to finish. Second control uses new field to prepare and TT742 to finish. '
        'Compare TT754 unchanged. Nominal TT670/656 only. No TT765 lessons used.',
        gate='Advance full field to native test on >=5 net saves pooled, <=2 losses, '
        'positive net on each panel and at least one opening rescue. Compare controls and '
        'check baseline agreement. No extensions to timing search.'))


def check():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())


def fit():
    check()
    start = process_time()
    with np.load(F.MODEL) as z:
        gain = z['gain']
    stride = F.D.prior.limits()[0][:5]
    samples,labels = [],[]
    n = 0
    for game in F.check()['games']:
        for h,t,*_ in F.D.E.T.examples(game):
            n += 1
            ref = np.array([s['ref'][:5] for s in h[t-7:t+21]])
            rate = np.diff(ref,axis=0)/stride
            s = np.stack([F.B.body(h[i]['q'],h[i-1]['q'],h[i]['ref']) for i in range(t-7,t+20)])
            drive = rate+s@gain.T
            for j in range(18):
                x = h[t-7+j]['x']
                if x is None or x[4]>=-.85:
                    break
                samples.append(x)
                labels.append(drive[j:j+10])
    assert n==960
    np.savez_compressed(BANK,x=np.array(samples),d=np.stack(labels))
    _write(ROOT/'fit.json',dict(protocol=_hash(PLAN),bank=_hash(BANK),n=n,
                                samples=len(samples),cpu=process_time()-start))
    print('examples',len(samples),flush=True)


class Field(P.Motor):
    def __init__(self):
        super().__init__()
        assert _hash(BANK)==_read(ROOT/'fit.json')['bank']
        with np.load(BANK) as z:
            self.field = F.D.E.T.J.Prior(Q.project(z['x'])/Q.SCALE,z['d'])

    def free(self,x):
        return self.field.predict(Q.project(x)/Q.SCALE).reshape(10,5)

    def finish(self,x,q,prev,ref,original=False):
        d = self.policy.read(10,x)[0][10:] if original else self.free(x)
        return self.readout(P.Memory('frozen'),x,q,prev,ref,d)[0]


def candidates():
    for name,folder in SOURCES.items():
        for i in range(24):
            file = folder/f'frozen-{i:02}.json.gz'
            for j,p in enumerate(_read(file)['points']):
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    if remaining(w['ticks'][6]['x'])>12.2:
                        t = w['t']
                        yield dict(panel=name,i=i,j=j,k=k,paid=c['legal'],t=t,
                                   first=k==0 and p['opening_count']==0),w,p['actions'][t:t+10]


def release(w):
    return next(j for j in range(10,21) if j==20 or remaining(w['ticks'][j]['x'])<=6.5)


def trial(m,w,tape):
    fast,g = U.E.D.T.fast,U.T.grader
    def grade(h,body,which):
        x = h[-1]['x']
        d = np.stack([m.finish(x,*body,a) for a in which])
        return U.E.grade(g,d,m.actor.gain,*body,m.limits[0])
    a,b = w['ticks'][9:11]
    h = w['pre']+w['ticks'][:11]
    fast.load_state(g,h,24)
    prior = grade(h,tuple(map(np.array,(b['q'],a['q'],b['ref']))),[True])
    t = release(w)
    h = w['pre']+w['ticks'][:t+1]
    # Use TT670's update for a variable number of preparation ticks.
    def move(wait):
        from unittest.mock import patch
        with patch.object(fast,'WARMUP',20):
            fast.load_state(g,h,20)
        e = g.engine
        stride,lo,hi = m.limits
        q,prev,ref = map(np.asarray,(h[20]['q'],h[19]['q'],h[20]['ref']))
        for j in range(6,t):
            x = h[j+14]['x']
            u = ((np.array(tape[j]) if j<10 else np.zeros(6)) if wait else
                 m.actor.act('optical',m.free(x)[0],q,prev,ref,m.limits))
            ref = np.clip(ref+stride*u,lo,hi)
            prev,q = q,U.R.propagate(e,ref)
            with patch.object(e,'propagate',lambda *_:None):
                y = np.array(h[j+15]['x'])
                packet = fast.SimpleNamespace(time=(j+15)*e.twin.control_dt,bounced=False,
                                                advance=lambda _,x=y:(x[:3],x[3:]))
                e.observe(j+15,fast.SimpleNamespace(latest=packet),q,ref)
        assert e.sync()
        g.decision_tick = e.tick
        return q,prev,ref
    wait = grade(h,move(True),[False])
    full = grade(h,move(False),[True,False])
    return np.vstack([prior,wait,full])


def stats(rows):
    paid = np.array([r['paid'] for r in rows])
    first = np.array([r['first'] for r in rows])
    y = np.array([r['grades'] for r in rows])[:,:,1].astype(bool)
    return dict(n=len(rows),actual=int(sum(paid)),agree=int(sum(paid==y[:,0])),
                wins=y.sum(0).tolist(),gain=(y&~y[:,:1]).sum(0).tolist(),loss=(~y&y[:,:1]).sum(0).tolist(),
                opening=(y&~y[:,:1]&first[:,None]).sum(0).tolist())


def run():
    check()
    U.E.F.compiled()
    U.init()
    start = process_time()
    m = Field()
    rows = [dict(c,release=release(w),grades=trial(m,w,tape).tolist()) for c,w,tape in candidates()]
    s = {k:stats([r for r in rows if r['panel']==k]) for k in SOURCES}
    a = stats(rows)
    advance = a['wins'][3]>=a['wins'][0]+5 and a['loss'][3]<=2 and a['opening'][3]>0 and all(
        v['wins'][3]>v['wins'][0] for v in s.values())
    print(s,a,advance)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),fit=_hash(ROOT/'fit.json'),
        roles=['base','wait','prepare','field'],panels=s,stats=a,advance=advance,rows=rows,cpu=process_time()-start))


if __name__=='__main__':
    {'design':design,'fit':fit,'run':run}[sys.argv[1]]()
