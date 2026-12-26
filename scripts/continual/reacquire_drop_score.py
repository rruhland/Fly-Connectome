"""CL1630. Keep both independent signals within the same observed departure."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import reacquire_drop as sim,release_memory as assisted
from .reacquire_drop import ROOT,fresh,panel,timing


def together(z,when):
    other = z['research']
    if when is None or other is None:
        return None
    lo,hi = sorted([other,when])
    if hi-lo>.080 or any(d['lock'] and lo<d['gate']['read']<=hi for d in z['history']):
        return None
    return hi


def report(cases):
    a = {}
    for key in cases[0]['times']:
        scores = [timing.score.grade(r,r['times'][key]) for r in cases]
        delta = [1000*(r['deadline']-r['times'][key]) for r,s in zip(cases,scores) if s=='timely']
        a[key] = dict(n=[scores.count(x) for x in ('timely','late','false','silent')],
                  median_lead_ms=float(np.median(delta)) if delta else None,
                  timely=[r['seed'] for r,s in zip(cases,scores) if s=='timely'],
                  wrong=[[r['seed'],r['kind']] for r,s in zip(cases,scores) if s=='false'])
    return a


def old_controls(source,files):
    checks = []
    learned = assisted.ROOT/'results.json'
    files.append(learned)
    weights = {(r['seed'],r['kind']):r for r in json.loads(learned.read_bytes())['rows']}
    for g in range(8):
        f = source/f'room-{g}.json.gz'
        files.append(f)
        for z in json.loads(gzip.decompress(f.read_bytes()))['rows']:
            if source==fresh.ROOT and z['seed']<162600:
                continue
            times = dict(raw=together(z,z['ready']))
            if source==fresh.ROOT:
                w = weights[z['seed'],z['kind']]
                for k in ('local','fixed','motion','rotated'):
                    s = w['scores'][k]
                    times[k] = together(z,w['t'] if s is not None and s>0 else None)
            checks.append({**z,'times':times})
    return report(checks)


def main():
    rows,cost = [],0.
    files = [Path(__file__),Path(assisted.__file__)]
    for g in range(8):
        f = ROOT/f'room-{g}.json'
        files.append(f)
        d = json.loads(f.read_bytes())
        cost += d['cpu']
        assert len(d['rows'])==4
        for r in d['rows']:
            parent = fresh.ROOT if r['seed']>=162600 else panel.ROOT
            a = json.loads(gzip.decompress((parent/f'room-{g}.json.gz').read_bytes()))
            source, = [z for z in a['rows'] if (z['seed'],z['kind'])==(r['seed'],r['kind'])]
            assert r['prefix']==source['prefix']
            times = {k:r[k] for k in ('ready','research','initial')}
            for key,a in r['views'].items():
                seq = a['attempts']
                if len(seq)>1:
                    assert seq[0]['end']<seq[1]['start']
                    assert seq[0]['outcome'] in ('rejected','timeout')
                t = a['at']
                if t is not None:
                    last = seq[-1]
                    assert last['start']<=last['locked']<=last['cue']<=last['end']==t
                times[key] = t
                times[key+'_both'] = together(source,t)
            rows.append(dict(r,times=times))
    stats = {'all':report(rows),'lower':report([r for r in rows if r['kind']=='abort']),
             'hold':report([r for r in rows if r['kind']!='abort']),
             'cl1624':old_controls(panel.ROOT,files),'cl1626':old_controls(fresh.ROOT,files)}
    for k,t in stats.items():
        print(k,[(m,s['n']) for m,s in t.items()])
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(rows=rows,results=stats,cpu=cost+process_time(),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                        for p in files}),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
