"""CL1287. Adapt model confidence by axis using only preceding visible errors."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import process_time
import numpy as np

from .ball_gap_score import gap,source

ROOT = Path('artifacts/cl1287_axis_trust')
KEYS = ('frozen','reset','cold','online')


class Confidence:
    def __init__(self,prior):
        self.prior = np.asarray(prior)
        self.models = dict(online=gap.Fit(prior),cold=gap.Fit(np.zeros_like(prior)))
        self.error = np.tile([.6,2.],(4,1))

    def predict(self, features):
        x, current, line = features
        pred = dict(hold=current,linear=line,frozen=line+x@self.prior)
        for k,m in self.models.items():
            pred[k] = line+x@np.linalg.solve(m.a,m.b)
        ensemble = np.array([pred[k] for k in KEYS])
        weights = self.error**-2
        pred['equal'] = ensemble.mean(axis=0)
        pred['trust'] = (weights*ensemble).sum(axis=0)/weights.sum(axis=0)
        return {k:v.tolist() for k,v in pred.items()}

    def drop(self, marks, start):
        self.models['reset'] = gap.Fit(self.prior)
        history = []
        rows = []
        for j,m in enumerate(p for p in marks if p.read>=0):
            if j>=start and (j-start)%7<2:
                prediction = {}
                if len(history)>=2 and (f:=gap.features(*history[-2:],m.frame)) is not None:
                    prediction = self.predict(f)
                rows.append(dict(age=m.frame-history[-1].frame if history else None, estimate=prediction,
                                 target=None if m.dx is None or m.gap is None else [m.dx,m.gap]))
                continue
            if m.dx is None or m.gap is None:
                continue
            target = np.array([m.dx,m.gap])
            examples = [f for a,b in zip(history,history[1:]) if (f:=gap.features(a,b,m.frame)) is not None]
            # All confidence evaluations precede all fits on this observation.
            for f in examples:
                preds = self.predict(f)
                self.error += (target-np.array([preds[k] for k in KEYS]))**2
            for x,_,line in examples:
                for model in self.models.values():
                    model.update(x,target-line)
            history = [p for p in history if m.frame-p.frame<=240]+[m]
        return rows


def replay(histories, prior):
    phases = []
    for start in range(2,9):
        first, later = [], []
        for stream in histories:
            session = Confidence(prior)
            for j,(_,marks) in enumerate(stream):
                (later if j else first).extend(session.drop(marks,start))
        phases.append(dict(first=first,later=later))
    def summarize(p):
        rows = [r for z in p for r in z['later']]
        return dict(first=gap.grade([r for z in p for r in z['first']]), later=gap.grade(rows),
                    short=gap.grade([r for r in rows if r['age'] is not None and r['age']<=50]),
                    long=gap.grade([r for r in rows if r['age'] is not None and r['age']>50]))
    return dict(all=summarize(phases), offsets=[summarize([p]) for p in phases])


def main():
    start = process_time()
    base = ROOT.parent/'cl1286_ball_gap/results.json'
    previous = json.loads(base.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',base,*map(Path,previous['pins'])}
    prior = json.loads(gap.PRIOR.read_text())
    raw = subprocess.check_output(['git','show',previous['source']])
    assert sha256(raw).hexdigest()==previous['sha256']
    data = dict(desk=[list(source.return_track.read(StringIO(raw.decode('utf-8-sig'))))])
    for p,k in [(source.PANEL,'balanced'),(ROOT.parent/'cl1272_elbow_play','online')]:
        data[k] = [list(source.simulation(p/f'part-{g}.json.gz',k)) for g in range(4)]
    result = {k:replay(streams,prior) for k,streams in data.items()}
    d = dict(stats=result,cpu=process_time()-start,source=previous['source'],sha256=previous['sha256'],
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    for k,v in result.items():
        print(k,d['cpu'],{m:np.round(a,3).tolist() for m,a in v['all']['later']['mae'].items()})


if __name__=='__main__':
    main()
