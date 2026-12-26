"""CL1183. Descriptive comparison to the original shorter CL1178 wide setup."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from . import range_play,frame_age
from .launch_play_score import sim,audit


def compare():
    start = process_time()
    groups,waits,traces,scores = {},{},{},{}
    files = {Path(__file__)}
    for study,k in ((range_play,'passive'),(frame_age,'wide')):
        path = study.ROOT/'results.json'
        source = json.loads(path.read_text())
        files.update([path,*map(Path,source['pins'])])
        groups[k],waits[k],scores[k] = (source[key][k] for key in ('groups','waits','statistics'))
        traces.update({(k,r['seed']):r for g in range(4) for r in sim.play.read(study.path(g)) if r['role']==k})
    rows = []
    for a,b in zip(groups['passive'],groups['wide'],strict=True):
        after,before = traces['passive',a['seed']],traces['wide',b['seed']]
        assert all(after[k]==before[k] for k in ('seed','offer','angle','level','mode','warm','sign'))
        if not a['offer']:
            assert after['x']==before['x'] and after['idle']==before['idle']
        rows.append(dict(seed=a['seed'],offer=a['offer'],after=a['active'],before=b['active']))
    assert len(rows)==32
    result = audit.compare('passive','wide',groups,traces,waits,scores)
    result['new_sustained'] = sorted(set(scores['passive']['sustained'])-set(scores['wide']['sustained']))
    result['removed_sustained'] = sorted(set(scores['wide']['sustained'])-set(scores['passive']['sustained']))
    return dict(rows=rows,contrast=result,
                pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
                cpu=process_time()-start)


if __name__=='__main__':
    report = compare()
    (range_play.ROOT/'wide.json').write_text(json.dumps(report,allow_nan=False)+'\n')
    print(report['contrast']['checks'],report['contrast']['new_sustained'],report['cpu'])
