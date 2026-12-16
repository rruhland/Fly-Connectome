"""CL352. First return evidence in a paired ordinary and altered arena."""
from collections import Counter
from pathlib import Path
import numpy as np
from . import opening_drop as job
from .opening_drop import ROOT,ROLES,_read,_write,digest


def outcome(events):
    hit = any(e['side']==1 for e in events if e['kind']=='contact')
    won = any(e['side']==1 for e in events if e['kind']=='legal_return')
    failure = None if won else next(e['reason'] for e in events if e['kind']=='point')
    return dict(hit=hit,won=won,failure=failure)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(job.__file__)}
    player = job.center.Player(body.Arm(),True)
    rows = []
    cpu = 0.
    examples = list(job.cases(files))
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        for r,(level,p,b,req,cue) in zip(d['rows'],examples[slot::4],strict=True):
            u,tick = job.options(player,p,b,req,cue)
            assert (level,p['card']['id'],tick)==(r['level'],r['launch'],r['tick'])
            np.testing.assert_array_equal(u,r['u'])
            np.testing.assert_array_equal(u[1],u[2])
            v = dict(zip(ROLES,map(outcome,r['events']),strict=True))
            for k,factual in (('last',p),('frozen',b)):
                actual = outcome([e for e in factual['events'] if e['step']>cue])
                assert (v[k]['hit'],v[k]['won'])==(actual['hit'],actual['won'])
            rows.append(dict(launch=r['launch'],level=level,outcomes=v))
    assert len(rows)==len({r['launch'] for r in rows})==12
    scores = {}
    for role in ROLES:
        group = [r['outcomes'][role] for r in rows]
        scores[role] = dict(legal=sum(r['won'] for r in group),contacts=sum(r['hit'] for r in group),
                  faults=dict(Counter(r['failure'] for r in group if not r['won'])))
    possible = [sum(r['level']==k and any(r['outcomes'][m]['won'] for m in ('teacher','crossing'))
                     for r in rows) for k in (65,53)]
    return dict(rows=rows,scores=scores,cpu=cpu,possible=possible,ordinary=scores['ordinary']['legal']>=6,
            teacher=sum(possible)>=6 and min(possible)>=2,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['possible'],d['ordinary'],d['teacher'],d['scores'])
