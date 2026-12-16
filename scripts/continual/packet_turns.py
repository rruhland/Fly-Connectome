"""Post hoc decomposition of CL356 errors. Never used at decision time."""
from pathlib import Path
from collections import defaultdict
import numpy as np
from . import packet_age as task
from .packet_age import ROOT,_read,_write,digest


def report():
    age = 3
    files = {Path(__file__),Path(task.__file__)}
    def load(path):
        files.add(path)
        return _read(path)
    data = load(ROOT/'errors-3.json.gz')
    subsets = defaultdict(list)
    def classify(scope,stream,rows):
        for r in rows:
            if r['status']!='valid':
                continue
            i = r['t']
            origin,target = [np.asarray(stream[j]) for j in (i-age,i)]
            change = np.linalg.norm(target[3:]-origin[3:]+[0.,0.,9.81*age/60])
            subsets[scope+('_jump' if change>.75 else '_smooth')].append(r)
    source = load(task.data.play.ROOT/'center'/'live-0.json.gz')
    for g,records in list(zip(source['games'],data['table'],strict=True))[12:]:
        for p in g['points']:
            rows = [r for r in records if r['point']==p['point_index']]
            assert len(rows)==len(p['obs'])
            classify('late',[v[1] for v in p['obs']],rows)
    for j,rows in enumerate(data['releases']):
        d = load(task.data.wrist.ROOT/f'case-{j}.json.gz')
        source, = [k for k in d['rows'] if k['role']=='online']
        stream = [v[0] for v in source['history']]
        classify('wrist',stream,rows)
        classify('first',stream,[r for r in rows if r['status']=='valid'][:20])
    return dict(groups={k:task.summary(v)['all'] for k,v in subsets.items()},
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'turns.json',d)
    for key,group in d['groups'].items():
        print(key,group['n'],[round(group['mean'][n]*1000,2) for n in ('carry','cold','frozen','drag')])
