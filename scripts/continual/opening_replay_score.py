"""CL1239. Measure what transfers across saved physical activation histories."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import opening_replay as tool,cross_axis

ROOT = Path('artifacts/cl1239_opening_replay')


def assess(rows):
    stats = tool.summary(rows)
    for name in ('adapted','similar'):
        gains = np.subtract(stats['initial']['by_attempt'],stats[name]['by_attempt'])
        stats[name].update(outside=float(sum(gains)-max(gains)),wins=int(np.sum(gains>0)),
                           percent=float(100*gains.mean()/stats['initial']['mean']))
    return stats


def main():
    start = process_time()
    logs = tool.arm.logs
    raw = logs.recorded()
    sessions = list(logs.read(StringIO(raw)))
    assert [k for k,_ in sessions]==list(map(str,range(41,59)))
    rows = tool.review(StringIO(raw))['rows']
    memory = tool.Memory()
    cold = [memory.follow(k,t) for k,t in sessions[10:]]
    for r,c in zip(rows[10:],cold,strict=True):
        assert all(r[k]==c[k] for k in ('initial','times','actual','requested','id'))
    assert cold[0]['initial']==cold[0]['adapted']==cold[0]['similar']
    files = {Path(__file__),Path(tool.__file__),Path(logs.__file__),Path(cross_axis.__file__),
             Path(tool.arm.__file__),tool.arm.PRIOR,ROOT/'PROTOCOL.md'}
    d = dict(source=logs.SOURCE,digest=sha256(raw.encode()).hexdigest(),rows=rows,cold=cold,
             previous=assess(rows[:10]),transfer=assess(rows[10:]),reset=assess(cold),cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    for s in ('transfer','reset'):
        for k,v in d[s].items():
            print(s,k,round(v['mean'],3),np.round(v['each'],2),np.round(v['axes'],3),
                  v['five'],v['missed'],v['false'],v['time_error'],v.get('wins'),v.get('outside'))
    print(d['cpu'])


if __name__=='__main__':
    main()
