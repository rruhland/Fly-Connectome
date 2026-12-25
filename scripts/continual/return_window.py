"""CL1067. Predict interruption of recovery from visible departures."""
from pathlib import Path
from time import process_time
import numpy as np

from . import response_persistence as alt
from .response_persistence import old,digest,worker

ROOT = Path('artifacts/cl1067_return_window')
PANELS = dict(practice=old.motor.ROOT/'carry/live-3.json.gz',sample=old.ROOT/'reset/live-1.json.gz',
              current=alt.ROOT/'current/live-1.json.gz',recent=alt.ROOT/'recent/live-2.json.gz')
METHODS = ('constant','frozen','continue','cold')


def intervals(games):
    for i,g in enumerate(games):
        offset = 0
        for p in g['points']:
            obs = p['obs']
            q = np.array([v[2][:5] for v in obs])
            home = obs[0][3][:5]
            offers = [r for r in g['requests'] if offset<=r['tick']<offset+len(obs)]
            assert len(offers)==p['offers']
            for a,b in zip(offers,offers[1:]):
                t,end = a['recovery']-offset,b['tick']-offset
                assert 0<=t<end
                x = obs[t][1]
                visible = x is not None and x[4]>.85
                key = [1.,0.,0.,0.] if not visible else [1.,1.,(3.5/x[4]-1.),x[5]]
                error = np.rad2deg(abs(q[t:end+1]-home)).max(axis=1)
                outside = np.flatnonzero(error>1.)
                arrival = 0 if not len(outside) else int(outside[-1]+1)
                yield dict(game=i,tick=a['recovery'],key=key,window=end-t,visible=visible,
                           remaining=end-t-arrival,at_cue=float(error[-1]),until=arrival)
            offset += len(obs)


def predict(memory,key):
    if not memory:
        return 0.
    x,y = map(np.array,zip(*memory))
    w = np.linalg.solve(x.T@x+np.diag([0.,1.,1.,1.]),x.T@y)
    return float(w@key+np.quantile(y-x@w,.1))


def forecast(practice,rows):
    constant = float(np.quantile([r['window'] for r in practice],.1))
    bank = [(r['key'],r['window']) for r in practice]
    seen,out = [],[]
    for r in rows:
        x = r['key']
        values = dict(constant=constant,frozen=predict(bank,x),
                      **{'continue':predict(bank+seen,x)},cold=predict(seen,x))
        out.append(dict(r,prediction=values))
        seen.append((x,r['window']))
    return out


def grade(rows):
    def one(k):
        d = np.array([r['window']-r['prediction'][k] for r in rows])
        return dict(loss=float(np.maximum(.1*d,-.9*d).mean()),late=int(sum(d<0.)),
                    unused=float(np.maximum(d,0.).mean()),worst=float(max(0.,-d.min())))
    def dist(k):
        return np.percentile([r[k] for r in rows],[0,10,50,90,100]).tolist()
    methods = {k:one(k) for k in METHODS}
    a = methods['continue']
    passed = (a['loss']<min(methods[k]['loss'] for k in ('constant','frozen')) and
              a['late']<=methods['constant']['late'])
    return dict(n=len(rows),missing=sum(not r['visible'] for r in rows),methods=methods,
                passed=passed,late_motion=sum(r['remaining']<0 for r in rows),
                **{k:dist(k) for k in ('window','until','at_cue','remaining')})


def main():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),*PANELS.values()}
    data = {}
    for k,p in PANELS.items():
        d = worker._read(p)
        assert all(digest(f)==v for f,v in d['pins'].items())
        data[k] = list(intervals(d['games']))
    practice = data.pop('practice')
    rows = {k:forecast(practice,v) for k,v in data.items()}
    scores = {k:grade(v) for k,v in rows.items()}
    for k,v in scores.items():
        print(k,v)
    report = dict(practice=practice,rows=rows,scores=scores,cpu=process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    worker._write(ROOT/'results.json',report)
    print(report['cpu'])


if __name__=='__main__':
    main()
