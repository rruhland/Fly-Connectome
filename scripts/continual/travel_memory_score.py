"""CL1364. Same command tape, previously unobserved motion after long excursions."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import travel_memory, coast_play, span_motor, command_overlap
from .cross_axis import STEP

ROOT = Path('artifacts/cl1364_travel_memory')
PLANTS = ('normal','limited','mid','switch')
SOURCES = (coast_play.ROOT/'base',span_motor.ROOT/'removed')


def fraction(plant,i):
    return dict(normal=0.,limited=1.,mid=.5,switch=float(3<=i<=5))[plant]


def motion(r):
    rows = r['warm']+r['idle']+r['prefix']['prep']+r['trace']
    u = np.array([s['issued'][1] for s in rows])/STEP
    q = np.array([s['encoder'][0 if len(s['encoder'])==3 else 1] for s in rows])/STEP
    return u,q


def physical(rows,curve,plant):
    # Replay complete histories. Keep the same measured settling disturbance
    # for the same requested actions. Only the delayed internal targets differ.
    chunks = [motion(r) for r in rows]
    u,q = (np.concatenate(v) for v in zip(*chunks,strict=True))
    fraction_at = np.concatenate([np.full(len(c[0]),fraction(plant,i)) for i,c in enumerate(chunks)])
    filtered = u.copy()
    for j,x in enumerate(u):
        ref = filtered[j-3] if j>=3 else 0.
        filtered[j] = min(ref+16,max(ref-16,x))
    before = np.r_[0.,curve]
    gains = .96*before+.04*np.r_[curve,curve[-1]]
    def effect(x):
        return np.convolve(x,np.diff(gains,prepend=0.))[:len(x)]
    delta = np.r_[0.,effect((filtered-u)*fraction_at)[:-1]]
    base = np.array([t['measured'][1] for r in rows
                     for t in r['warm']+r['idle']+r['prefix']['prep']+r['trace']])/STEP
    np.testing.assert_array_equal(np.floor(base+.5),q)
    out = np.floor(base+delta+.5)
    j = 0
    for i,(commands,_) in enumerate(chunks):
        end = j+len(commands)
        yield commands,out[j:end]
        j = end


def score(rows,curve,plant):
    memory = travel_memory.Travel()
    trial = []
    for i,(r,(u,q)) in enumerate(zip(rows,physical(rows,curve,plant),strict=True)):
        if i:
            memory.soften()
        amount = fraction(plant,i)
        start = next((j for j,t in enumerate(r['trace']) if t['started']),None)
        stored = memory.probability
        if i:
            fresh = deepcopy(calibrated)
            # Retain only the last ten public command receipts for motor delay.
            # This gives both regressions identical state on resumption.
            fresh.taps[:] = memory.taps
            fresh.forecast = (fresh.weight*fresh.taps).sum(axis=1)
        else:
            fresh = travel_memory.Travel()
        forecasts = []
        for j,(x,y) in enumerate(zip(u,q,strict=True)):
            forecasts.append((memory.tick(x,y),fresh.tick(x,y)))
            if not i and j+1==len(r['warm']):
                calibrated = deepcopy(fresh)
                assert fresh.probability==.5
        record = dict(seed=r['seed'],offer=i,amount=amount,stored=stored,end=forecasts[-1])
        if start is not None:
            first = len(u)-len(r['trace'])+start
            # Choice h is the original public time prediction, prior to revision.
            h = r['trace'][start]['choice']['h']
            ids = dict(release=first,six=first+6,impact=first+max(0,int(np.floor(h))))
            record.update({k:forecasts[v] for k,v in ids.items()})
            record['h'] = h
        trial.append(record)
    return trial


def summary(rows):
    d = {}
    for phase in ('release','six','impact','end'):
        valid = [r for r in rows if phase in r]
        p = np.array([r[phase] for r in valid])
        a = np.array([r['amount'] for r in valid])[:,None]
        d[phase] = dict(n=len(valid),mae=abs(p-a).mean(axis=0).tolist(),
                        correct=((p-.5)*(a-.5)>0).sum(axis=0).tolist(),
                        confident=(abs(p-a)<.2).sum(axis=0).tolist(),mean=p.mean(axis=0).tolist())
    return d


def main():
    start = process_time()
    src = span_motor.ROOT/'results.json'
    curve = command_overlap.replay.newer.fork.sim.FIT
    files = {src,curve,Path(__file__),Path(travel_memory.__file__),ROOT/'PROTOCOL.md',
             *map(Path,json.loads(src.read_text())['pins'])}
    arms = np.array(json.loads(curve.read_text())['fits']['elbow'])
    histories = {k:[] for k in PLANTS}
    for folder in SOURCES:
        for g in range(4):
            path = folder/f'part-{g}.json.gz'
            files.add(path)
            with gzip.open(path) as f:
                rows = json.load(f)[:8]
            assert [r['offer'] for r in rows]==list(range(8))
            for plant in PLANTS:
                histories[plant].append(score(rows,arms[int(coast_play.play.job.run.alternate(g))],plant))
    stats = {k:summary(sum(v,[])) for k,v in histories.items()}
    for k,d in stats.items():
        print(k,[(f,np.round(r['mae'],3).tolist(),r['correct']) for f,r in d.items()])
    d = dict(histories=histories,stats=stats,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
