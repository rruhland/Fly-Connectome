"""CL429. Report the same opening with and without a queue."""
from pathlib import Path
from time import process_time
from . import first_response as trial
from .first_response import ROLES,ROOT,digest,_read,_write


def report():
    files = {Path(__file__),Path(trial.__file__)}
    rows,cpu = [],0.
    for slot in range(4):
        p = ROOT/f'case-{slot}.json.gz'
        files.add(p)
        d = _read(p)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        rows.extend(d['rows'])
    rows.sort(key=lambda r:r['i'])
    assert [r['i'] for r in rows]==list(range(16))
    stats = {}
    for k in ROLES:
        def wins(test):
            return {r['id'] for r in rows if r['outcomes'][test]['legal']}
        hit = sum(r['outcomes'][k]['hit'] for r in rows)
        blocks = [sum(r['outcomes'][k]['legal'] for r in rows[i:i+4]) for i in range(0,16,4)]
        stats[k] = dict(blocks=blocks,hit=hit,legal=len(wins(k)),saved=sorted(wins(k)-wins('actual')),
                       displaced=sorted(wins('actual')-wins(k)))
    return dict(stats=stats,cpu=cpu,base_gap=stats['instant']['legal']<=13,
        timing_gap=stats['known']['legal']>=stats['actual']['legal']+3,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k!='pins'})
