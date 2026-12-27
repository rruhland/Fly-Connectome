"""CL1794. Aggregate exposure, paired outcomes and full movement cost."""
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

ROOT = Path('artifacts/cl1794_side_play')
ROLES = ('original','rest','moving')


def movements(batch,key):
    ms = [x['motion'][key] for x in batch]
    rapid = sum(x['fast'] for x in ms)
    seconds = sum(x['seconds'] for x in ms)
    return dict(rapid=rapid,seconds=seconds,rate=rapid/seconds,
                jerk=float(np.mean([x['jerk_per_speed'] for x in ms])),
                peak_tail=max(x['tail'] for x in batch))


def total(batch):
    counts = np.array([x['n'] for x in batch])
    assert np.array_equal(counts,[x['phases'][6] for x in batch])
    return dict(scores=counts.tolist(),median=float(np.median(counts)),
                through=[int((counts>=k).sum()) for k in (1,2,3,4,8)],
                **{k:sum(x[k] for x in batch) for k in ('n','high','height','floor','strong')},
                **{k:movements(batch,k) for k in ('measured','issued')})


def results(data):
    rows = data[:24]
    assert len(data)==28 and all(not r[k]['marks'] for r in data[24:] for k in ROLES[1:])
    stats = {}
    for role in ROLES:
        batch = [r[role] if role=='original' else r[role]['summary'] for r in rows]
        stats[role] = total(batch)
    time = {}
    for k in ROLES[1:]:
        actions = [x for r in rows for x in r[k]['marks']]
        rate = [x['ms'] for x in actions]
        time[k] = dict(count=len(rate),max_ms=max(rate),median_ms=float(np.median(rate)),
            excess=sum(x['ms']+4.81>1000*(x['received']-x['stamp']) for x in actions))
    a,b,c = [stats[k] for k in ROLES]
    passes = c['n']-a['n']>=4 and c['through'][1]-a['through'][1]>=2 and all(
            not v or u for u,v in zip(c['scores'],a['scores'],strict=True))
    smooth = c['measured']['rapid']<=a['measured']['rapid'] and c['measured']['jerk']<=a['measured']['jerk']
    return dict(stats=stats,time=time,diagnostic=passes,more_than_rest=c['n']>b['n'],smooth=smooth,
                changed=[r['seed'] for r in rows if r['moving']['changed'] is not None],
                distinct=[r['seed'] for r in data if not r['same']])


def main():
    from hashlib import sha256
    start = process_time()
    files = [ROOT/f'checks-{i}.json.gz' for i in range(0,28,4)]
    raw = [json.loads(gzip.decompress(p.read_bytes())) for p in files]
    assert all(sha256(Path(k).read_bytes()).hexdigest()==v for d in raw for k,v in d['pins'].items())
    data = results([r for d in raw for r in d['rows']])
    files.append(Path(__file__))
    data.update(cpu=sum(d['cpu'] for d in raw)+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    with (ROOT/'results.json').open('x') as f:
        f.write(json.dumps(data,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
