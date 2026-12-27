"""CL1717. Repeat the exact prediction path with a high-resolution wall clock."""
from io import StringIO
import json
from pathlib import Path
from time import perf_counter_ns, process_time
from unittest.mock import patch

import numpy as np

from . import nonlinear_recall_trials as trial
from .nonlinear_recall_trials import old,model,ROOT,read,digest

OUT = ROOT/'clock.json'


def main():
    data = read(trial.OUT)
    assert all(digest(k)==v for k,v in data['pins'].items())
    raw = old.logs.recorded()
    motions = {k:np.array([v[1] for v in tape[:-1]]) for k,tape in old.logs.read(StringIO(raw))}
    prior = json.loads(old.arm_profile.PRIOR.read_bytes())['broad']
    players = dict(route=model.Bank(prior),pooled=model.servo.Body(prior))
    rows = []
    with patch.object(model,'process_time_ns',perf_counter_ns):
        for r,item in zip(data['rows'],old.streams([],raw),strict=True):
            _,kind,_,key,du,q = item
            writes = motions[key] if kind=='desk' else np.cumsum(du,axis=0)
            times = {}
            for k,player in players.items():
                report = model.run(player,du,q,writes)
                assert report['err']==r['scores'][k]['err']
                ms = report['ms']
                ms[0] += report['setup']
                times[k] = dict(ms=ms,tail=report['tail'],total=report['total'])
            rows.append(dict(kind=kind,key=key,**times))
    pins = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in (trial.OUT,Path(__file__))}
    with OUT.open('x') as f:
        json.dump(dict(pins=pins,rows=rows,cpu=process_time()),f,separators=(',',':'))
    print(process_time())


if __name__=='__main__':
    main()
