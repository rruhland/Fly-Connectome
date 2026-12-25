"""CL1113. Reissue each search from its own history before scoring new drops."""
import gzip
from pathlib import Path
import json
from time import process_time
import numpy as np
from . import joint_rhythm as job
from .joint_rhythm import base,desk,ROOT,ROLES,digest


def verify(g,d):
    live = [r for r in d['rows'] if 'at' in r]
    n = sum('at' in r for r in d['rows'][:4])
    for role in ROLES:
        study = d['training'][role]
        data = iter(study['practice'])
        def lookup(patterns):
            return [next(data) for p in patterns]
        patterns,seen,index = job.practice(lookup,g,role=='shared')
        assert patterns==study['patterns'] and next(data,None) is None
        assert index==study['chosen'] and all(len(x)==n for x in seen)
        batch = np.array(patterns)
        assert batch.shape==(512,30,3) and abs(batch).max()<=8
        assert (np.diff(batch,axis=-1).max()==0 and np.diff(batch,axis=-1).min()==0)==(role=='shared')
        for j,r in enumerate(live):
            v = r[role]
            if j<n:
                assert v['selected']==seen[index][j]
            checks = [z for z in study['verified'] if z['seed']==r['seed']]
            sel, = [z for z in checks if z['i']==index]
            np.testing.assert_allclose(sel['hits'],v['selected'][:4],rtol=0.,atol=1.e-8)
            assert np.any([base.events(z['hits']) for z in checks],axis=0).tolist()==v['possible']


def summary(rows):
    def count(hits):
        return np.array([base.events(h) for h in hits]).sum(0).tolist()
    old = count([r['reference'] for r in rows])
    options = [r for r in rows if 'at' in r]
    d = dict(n=len(rows),live=len(options),original=old)
    for k in ROLES:
        chosen = count([r[k]['selected'] for r in options])
        possible = np.array([r[k]['possible'] for r in options]).sum(0).tolist()
        changes = [[r['seed'],int(base.events(r[k]['selected'])[0])-int(base.events(r['reference'])[0])]
                   for r in options]
        d[k] = dict(selected=chosen,possible=possible,changes=[x for x in changes if x[1]])
    return d


def main():
    start = process_time()
    files = {Path(__file__)}
    groups,cpu = [],0.
    old = json.loads((desk.ROOT/'results.json').read_text())['rows']
    for g in range(4):
        p = ROOT/f'case-{g}.json.gz'
        files.add(p)
        d = json.loads(gzip.decompress(p.read_bytes()))
        for k,v in d['pins'].items():
            assert digest(k)==v
            files.add(Path(k))
        verify(g,d)
        for r,b in zip(d['rows'],old[8*g:8*g+8],strict=True):
            for k in ('g','level','seed','reference','at'):
                assert r.get(k)==b.get(k)
        groups.append(d['rows'])
        cpu += d['cpu']
    stats = {name:dict(all=summary(sum(panels,[])),panels=list(map(summary,panels)))
             for name,panels in [('practice',[r[:4] for r in groups]),('later',[r[4:] for r in groups])]}
    print([d['all'] for d in stats.values()])
    result = dict(stats=stats,cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
