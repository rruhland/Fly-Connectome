"""CL1286. Fitness of simulated priors for interrupted real and simulated tracks."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np

from . import ball_gap as gap, camera_future_score as source

ROOT = Path('artifacts/cl1286_ball_gap')


def score(records):
    first = [r for d in records if not d['j'] for r in d['rows'] if r['hidden']]
    later = [d for d in records if d['j']]
    rest = [r for d in later for r in d['rows'] if r['hidden']]
    missing = [r for d in records for r in d['rows'] if r['target'] is None]
    by_drop = []
    for d in later:
        a = gap.grade([r for r in d['rows'] if r['hidden']])
        if a['scored']:
            by_drop.append({k:np.subtract(a['mae'][k],a['mae']['online'])*a['scored'] for k in ('frozen','reset')})
    outside = {}
    for k in ('frozen','reset'):
        gains = np.array([d[k] for d in by_drop])
        outside[k] = dict(outside=(gains.sum(axis=0)-gains.max(axis=0)).tolist(),
                          better=(gains>1.e-9).sum(axis=0).tolist(), n=len(gains))
    return dict(first=gap.grade(first),later=gap.grade(rest),missing_under_mask=gap.grade(missing),
                short=gap.grade([r for r in rest if r['age'] is not None and r['age']<=50]),
                long=gap.grade([r for r in rest if r['age'] is not None and r['age']>50]), gain=outside)


def stream(history, prior, group):
    model = gap.Tracker(prior)
    return [dict(group=group, j=j, key=k, rows=model.drop(marks,gap.mask(j)))
            for j,(k,marks) in enumerate(history)]


def main():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__), Path(gap.__file__),Path(source.__file__),
             Path(source.data.__file__),Path(source.return_track.__file__)}
    def sim(root, role, group):
        f = root/f'part-{group}.json.gz'
        files.add(f)
        rows = list(source.simulation(f,role))
        assert len(rows)==8
        return rows
    training = gap.Tracker(np.zeros((gap.DIM,2)))
    for g in range(4):
        for _,marks in sim(source.SOURCE,'online',g):
            training.drop(marks)
    prior = np.linalg.solve(training.online.a,training.online.b)
    gap.PRIOR.write_text(json.dumps(prior.tolist(),allow_nan=False)+'\n')
    files.add(gap.PRIOR)
    raw = subprocess.check_output(['git','show',source.data.DESK])
    data = dict(desk=stream(source.return_track.read(StringIO(raw.decode('utf-8-sig'))),prior,0))
    assert len(data['desk'])==8
    for path,role in [(source.PANEL,'balanced'),(ROOT.parent/'cl1272_elbow_play','online')]:
        data[role] = [r for g in range(4) for r in stream(sim(path,role,g),prior,g)]
    report = {k:score(rows) for k,rows in data.items()}
    result = dict(records=data,stats=report,source=source.data.DESK,sha256=sha256(raw).hexdigest(),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
                  cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])
    for k,s in report.items():
        print(k,s['later'],s['gain'])


if __name__=='__main__':
    main()
