"""CL1624. Grade the exact observations consumed before each release decision."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from .swept_support_images import ROOT, FREE, HELD, KINDS, support_relock, sense


def outcomes(r,gate):
    read = r[gate]
    stamp = r[gate+'_stamp']
    if read is None:
        return {k:None for k in ['original',*sense.decisions(None)]}
    row, = [a for a in r['features'] if a['stamp']==stamp]
    assert row['read']==read and stamp<=read
    choices = sense.decisions(row['support'])
    return dict(original=read,**{k:read if v else None for k,v in choices.items()})


def grade(r,t):
    if t is None:
        return 'silent'
    if r['release'] is None or t<r['release']:
        return 'false'
    return 'timely' if t<r['deadline'] else 'late'


def report(rows,gate):
    out = {}
    raw = [outcomes(r,gate) for r in rows]
    for k in raw[0]:
        vals = [grade(r,a[k]) for r,a in zip(rows,raw)]
        lead = [1000*(r['deadline']-a[k]) for r,a,v in zip(rows,raw,vals) if v=='timely']
        counts = {label:[r['seed'] for r,v in zip(rows,vals) if v==label]
                  for label in ('timely','late','false','silent')}
        kinds = {kind:[sum(r['kind']==kind and v==category for r,v in zip(rows,vals))
                       for category in ('timely','late','false','silent')] for kind in KINDS}
        out[k] = dict(counts={k:len(v) for k,v in counts.items()},kinds=kinds,
           lead=float(np.median(lead)) if lead else None,
           errors=[(r['seed'],r['kind']) for r,v in zip(rows,vals) if v=='false'],
           timely=[(r['seed'],r['kind']) for r,v in zip(rows,vals) if v=='timely'])
    return out


def main():
    rows,files,cost = [],[Path(__file__)],0.
    for g in range(8):
        path = ROOT/f'room-{g}.json.gz'
        files.append(path)
        d = json.loads(gzip.decompress(path.read_bytes()))
        assert [r['kind'] for r in d['rows']]==list(KINDS)
        assert len({r['prefix'] for r in d['rows']})==1
        for r in d['rows']:
            assert r['seed']==162400+g
            assert r['research']==support_relock.decisions(r['history'])['relock']
            assert r['ready']==next((t['read'] for t in r['timeline'] if 'release' in t),None)
            assert r['ready_stamp']==next((t['release'] for t in r['timeline'] if 'release' in t),None)
            assert (r['kind'] in FREE)==(r['release'] is not None)
        rows.extend(d['rows'])
        cost += d['cpu']
    stats = {}
    for key in ('ready','research'):
        stats[key] = report(rows,key)
        for m,record in stats[key].items():
            print(key,m,record['counts'],record['lead'])
    elapsed = [t['elapsed_ms'] for r in rows for t in r['features']]
    data = dict(stats=stats,cpu=cost+process_time(),frames=len(elapsed),
            support_ms=np.quantile(elapsed,[.5,.95,.99,1]).tolist(),
            pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    with (ROOT/'results.json').open('x') as f:
        json.dump(data,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
