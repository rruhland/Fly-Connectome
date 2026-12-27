"""CL1710. Learn how to use changes in overall response time."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import ready_position_trial as acquire, paired_spin_drive as practice
from .ready_from_table import fit, run, src, films, motion, ref, screen, evidence, condition
from .paired_spin_drive import film, motor, timing

ROOT = Path('artifacts/cl1710_delay_readout')
CENTERS = [8.,5.,2.,-1.]
N,ROUNDS = 52,12
MODES = ('prior','signed','reverse','first')


def moment(w):
    """Time in sample intervals. A small prior mass limits near-zero divisions."""
    return (w@np.arange(8)+.25*2.5)/np.maximum(.50,w.sum(axis=1)+.25)


def cue(u,q,constants):
    mean,cov = constants
    updated = condition(u,q,mean,cov)
    return float(np.clip((moment(updated)-moment(mean)).mean(),-1,1))


def shape(rng,slow):
    # Simulator for practice only. Joint parameters vary within a group.
    base = rng.uniform(.66,.94) if slow else rng.uniform(1.30,2.06)
    w = base*rng.uniform(.81,1.19,(3,1))
    d = rng.uniform(.74,1.75,(3,1)) if slow else rng.uniform(.0,.55,(3,1))
    z = rng.uniform(.51,.93,(3,1))
    t = w*np.maximum(0.,np.arange(1,10)-d)
    k = np.sqrt(1-z*z)
    y = 1-np.exp(-z*t)*(np.cos(k*t)+z*np.sin(k*t)/k)
    y[:,-1] = 1.
    return y


def case(e,row,laws,j,constants):
    p = e['p'][0].copy()
    if laws is not None:
        arm = p[31:58].reshape(3,9)
        arm[:] = laws[int(j in (2,3))]*arm[:,8:]
    u,q = evidence(p,row,laws is None)
    signal = cue(u[:-1],q[:-1],constants)
    h = [f['choice']['originalH'] for f in e['frames']]
    basis = practice.grid.prior.basis(h,CENTERS) if h else np.zeros((0,4))
    return e,p,fit.baseline(e),basis,signal


def episodes(files,test):
    constants = acquire.learned()
    rng = np.random.default_rng(171011 if test else 171010)
    for key in (['recent'] if test else list(film.PANELS)):
        histories = films.histories(files) if test else film.histories(files,key)
        for g,hist in enumerate(histories):
            path = films.sim.path(g,'erase') if test else film.PANELS[key].ROOT/f'tree-{g}.json.gz'
            files.append(path)
            rows = json.loads(gzip.decompress(path.read_bytes()))[:-1]
            assert [r['seed'] for r in rows]==[e['r']['seed'] for e in hist]
            for a in (range(-1,4) if test else range(2)):
                laws = None if a<0 else [shape(rng,bool(a%2)),shape(rng,not a%2)]
                yield g,a,[case(e,row,laws,j,constants) for j,(e,row) in enumerate(zip(hist,rows,strict=True))]


def evaluate(play,sim,batch,w):
    advantage = []
    for g,a,cases in batch:
        memory = run.start(len(w))
        for e,p,x,z,signal in cases:
            if not e['frames']:
                continue
            u,q = play(p,e,fit.rates(x,z*signal,w),memory)
            motor.check_commands(e,u)
            y = np.stack([practice.score(sim(timing.desynchronize(p,t),u,e['setup']),e) for t in (0,-6,6)])
            gain = y-y[:,:1]
            net = gain+.65*gain.clip(max=0)
            cost = motion.motion(e,q,u)[0]
            v = .45*net.mean(0)+.30*net[0]+.25*(y.min(0)-y[:,0].min())-cost
            advantage.append(v-v[0])
    return np.mean(advantage,axis=0)-.0006*np.mean(w*w,axis=(1,2))


def sources():
    return [ROOT/'PROTOCOL.md',Path(__file__),acquire.TRAIN,Path(acquire.__file__),
             Path(acquire.train.__file__),Path(practice.__file__),Path(practice.grid.__file__),
             Path(fit.__file__),Path(practice.grid.prior.__file__),Path(motor.__file__),
             Path(timing.__file__),fit.FIT,*run.sources()]


def learn():
    files = sources()
    batch = list(episodes(files,False))
    rng = np.random.default_rng(171012)
    trace = []
    best = mean = zero = np.zeros((len(CENTERS),3))
    spread = np.full_like(mean,4.)
    with fit.runtime() as (play,sim):
        for j in range(ROUNDS):
            d = (.76*rng.normal(size=(N//2,*mean.shape))+.65*rng.normal(size=(N//2,len(mean),1)))*spread
            w = np.concatenate(([zero,best,mean],mean+d,mean-d)).clip(-14,14)
            value = evaluate(play,sim,batch,w)
            elite = np.argsort(-value,kind='stable')[:8]
            best = w[elite[0]]
            assert value[0]==0 and np.isfinite(value).all()
            trace.append(dict(value=float(value.max()),w=best.tolist()))
            mean = .2*mean+.8*w[elite].mean(0)
            spread = np.maximum(.3,.45*spread+.55*w[elite].std(0))
            print(j,value.max(),ref.job.cpu(),flush=True)
    with (ROOT/'fit.json').open('x') as f:
        json.dump(dict(weights=best.tolist(),centers=CENTERS,trace=trace,cpu=ref.job.cpu(),
                       pins=src.pins(files)),f,allow_nan=False)
        f.write('\n')


def compare(play,sim,cases,w):
    memory = run.start(len(MODES))
    rows = []
    for j,(e,p,x,z,s) in enumerate(cases):
        signals = np.array([0.,s,-s,cases[0][-1]])
        u,q = play(p,e,fit.rates(x,z,signals[:,None,None]*w),memory)
        motor.check_commands(e,u)
        y = [sim(timing.desynchronize(p,t),u,e['setup']) for t in (0,-6,6)]
        n,high = [run.fit.prev.count(y[0],e['deadline'],mm) for mm in (45,50)]
        floor = np.minimum(n,np.minimum(*[run.fit.prev.count(a,e['deadline']) for a in y[1:]]))
        a,b,c = motion.motion(e,q,u)[1:] if e['frames'] else [np.zeros(len(n))]*3
        if j==0:
            np.testing.assert_array_equal(u[1],u[3])
        rows.append(dict(seed=e['r']['seed'],offer=j,group=e['r']['group'],level=p[109],
                    signal=s,hits=n.tolist(),high=high.tolist(),floor=floor.tolist(),
                    turns=a.tolist(),issued=b.tolist(),tail=c.tolist(),changed=(u!=u[:1]).any((1,2)).tolist(),
                    response=p[31:58].tolist(),pitch=u[:,:,1:4].astype(int).tolist()))
    return rows


def test():
    files = [*sources(),ROOT/'fit.json',Path(screen.__file__)]
    model = json.loads(files[-2].read_bytes())
    assert src.pins(list(map(Path,model['pins'])))==model['pins']
    data = {'original':[],'switch':[]}
    with fit.runtime() as (play,sim):
        for g,a,cases in episodes(files,True):
            rows = compare(play,sim,cases,np.array(model['weights']))
            data['switch' if a>=0 else 'original'].extend(rows)
            if a<0:
                for r,(e,*_) in zip(rows,cases,strict=True):
                    np.testing.assert_array_equal(r['pitch'][0],e['tape'][:,1:4])
    stats = {k:screen.report(k,rows,MODES) for k,rows in data.items()}
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(data=data,stats=stats,modes=MODES,
                          pins=src.pins(files),cpu=ref.job.cpu()),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    import sys
    (learn if sys.argv[1]=='fit' else test)()
