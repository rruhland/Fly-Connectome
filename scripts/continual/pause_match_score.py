"""CL1626. Evaluate visual coverage and the intersection of independent checks."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

from . import pause_match_images as archive
from .pause_match_images import ROOT, observer, timing, KINDS


def both(a,b):
    return None if a is None or b is None else max(a,b)


def grade(r):
    data = timing.trial(r)
    t = data['times']
    cue = t['full']
    if cue is not None:
        first = next(a for a in data['trace'] if a['read']==cue and a['v'] is not None and
                     a['acceleration']>=3. and a['v']>=.28 and a['valid'] and
                     evidence(r,a['t']))
        point, = [a['support'] for a in r['features'] if a['stamp']==first['t']]
        data['source'] = first['t']
        checks = observer.verify(point)
    else:
        checks = dict(left=False,right=False,both=False,scalar=False)
    t.update({k:cue if v else None for k,v in checks.items()})
    t['raw_intersection'] = both(t['ready'],t['research'])
    t['checked_intersection'] = both(t['both'],t['research'])
    return data


def evidence(r,t):
    m, = [a['support'] for a in r['features'] if a['stamp']==t]
    return timing.sense.decisions(m)['local'] and all('local' in v for v in m['flanks'])


def main():
    files = [Path(__file__),Path(archive.__file__),ROOT/'PROTOCOL.md',Path(timing.score.__file__)]
    rows = []
    cost = 0.
    for g in range(8):
        path = ROOT/f'room-{g}.json.gz'
        files.append(path)
        d = json.loads(gzip.decompress(path.read_bytes()))
        cost += d['cpu']
        group = d['rows']
        if not g:
            known = grade(group.pop(0))
            assert (known['seed'],known['kind'])==(162407,'hidden')
        assert [r['kind'] for r in group]==list(KINDS)
        assert all(r['seed']==162600+g for r in group)
        assert len({r['prefix'] for r in group})==1
        rows.extend(grade(r) for r in group)
    report = {k:timing.summary(v) for k,v in [('all',rows),('first',rows[:44]),('shake',rows[44:])]}
    for mode,d in report['all'].items():
        print(mode,d['timely'],d['late'],len(d['wrong']),d['lead'])
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(rows=rows,known=known,report=report,cpu=cost+process_time(),
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}),
             f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
