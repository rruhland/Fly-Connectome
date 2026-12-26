"""CL1604. Cross all three visits while retaining identical launch schedules."""
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import response_revisit as mem
from .response_revisit import fit, ref, law, fork, src

ROOT = Path('artifacts/cl1604_body_order')
MODES = (*mem.MODES,'latest')


class Latest(mem.Memory):
    def select(self):
        values,weights = super().select()
        weights.fill(0.)
        weights[-1] = 1.
        return values,weights


def act(sim,layout,data,w):
    sessions = {m:mem.Memory(m) for m in mem.MODES}
    before = sessions.pop('delete')
    sessions['latest'] = Latest('last')
    sessions['delete'] = before
    rows = []
    for e,z in data:
        row = mem.run(sim,sessions,layout,e,z,w)
        rows.append(row)
    return rows


def contrast(streams,other):
    rows = []
    for final in (0,1):
        middle = final^other
        a = streams[(final,middle,final)][4:]
        b = streams[(1-final,middle,final)][4:]
        for p,q in zip(a,b,strict=True):
            assert p['seed']==q['seed'] and p['active']==q['active']
            for role in ('local','fixed'):
                assert p['table'][role]==q['table'][role]
            rows.append(dict(panel=p['panel'],group=p['group'],seed=p['seed'],arm=final,middle=middle,
                         offer=p['offer'],same=p['table'],different=q['table']))
    return rows


def score(rows,m):
    x = {}
    for key in ('same','different'):
        t = [r[key][m] for r in rows]
        hits = np.array([v['hits'] for v in t])
        x[key] = dict(hits=int(hits.sum()),by_offer=[int(hits[j::2].sum()) for j in (0,1)],
            rapid=sum(v['motion']['measured']['rapid'] for v in t if v['motion']),
            mae=float(np.concatenate([v['errors'] for v in t if v['errors']]).mean()))
    change = np.array([r['same'][m]['hits']-r['different'][m]['hits'] for r in rows])
    x['gains'] = int(np.maximum(change,0).sum())
    x['losses'] = int(np.maximum(-change,0).sum())
    x['omit'] = [int(sum(c for r,c in zip(rows,change) if r['group']!=g)) for g in range(4)]
    return x


def main():
    path = mem.ROOT/'results.json.gz'
    old = json.loads(gzip.decompress(path.read_bytes()))
    files = [Path(k) for k in old['pins'] if ':' not in k]
    assert all(old['pins'][k]==h for k,h in src.pins(files).items())
    files += [ROOT/'PROTOCOL.md',Path(__file__),path]
    w = np.array(json.loads((mem.TRAIN/'fit.json').read_bytes())['models']['free']['w'])
    archive = {(r['panel'],tuple(r['layout']),r['seed']):r for r in old['rows']}
    all_rows = {0:[],1:[]}
    records = []
    matched = 0
    with law.runtime(fork) as sim:
        for panel,data in mem.dataset(files):
            streams = {}
            for layout in product((0,1),repeat=3):
                rows = act(sim,layout,data,w)
                streams[layout] = rows
                records.extend(rows)
                if layout in mem.ARMS:
                    for r in rows:
                        previous = archive[panel,layout,r['seed']]
                        for k in mem.MODES:
                            assert previous['table'][k]==r['table'][k]
                        matched += 1
            for other in all_rows:
                all_rows[other].extend(contrast(streams,other))
            print(panel,ref.job.cpu(),flush=True)
    assert matched==96
    stats = {k:{m:score(rows,m) for m in MODES} for k,rows in all_rows.items()}
    for k in stats:
        for m,s in stats[k].items():
            print(k,m,s['same']['hits'],s['different']['hits'],s['gains'],s['losses'])
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(stats=stats,rows=records,pins=src.pins(files),
            cpu=ref.job.cpu(),verified=matched),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
