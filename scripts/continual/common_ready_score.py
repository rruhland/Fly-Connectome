"""CL288. Charge previous wins and report stable low options separately."""
from pathlib import Path
from . import common_ready as job
from .common_ready import ROOT,digest,_read,_write


def summary(rows,role):
    low = [r['trials'][role] for r in rows if r['low']]
    assert not any(r['trials']['stock']['won'] for r in rows if r['low'])
    gained = []
    lost = []
    for r in rows:
        a,b = r['trials']['stock'],r['trials'][role]
        if a['won']!=b['won']:
            (gained if b['won'] else lost).append([r['launch'],r['index'][2]])
    return dict(n=len(rows),won=sum(r['trials'][role]['won'] for r in rows),
               stable=sum(r['trials'][role]['stable'] for r in rows),
               invalid=sum('invalid' in r['trials'][role] for r in rows),
               low=len(low),low_stable=sum(v['stable'] for v in low),low_won=sum(v['won'] for v in low),
               low_touch=sum(v['hit'] for v in low),gained=gained,lost=lost,
               margin=sum(v['stable'] for v in low)-len(lost))


def report():
    files = {Path(__file__),Path(job.__file__),ROOT/'PROTOCOL.md'}
    data = []
    cpu = 0.
    for p in range(2):
        path = ROOT/f'panel-{p}.json'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        data.append(d['rows'])
    rows = data[0]+data[1]
    assert len(rows)==len(set(tuple(v['index']) for v in rows))==85
    scores = {k:[summary(group,k) for group in (*data,rows)] for k in ('stock','wait','ready')}
    assert scores['stock'][2]['won']==57
    a,b,pool = scores['ready']
    passed = pool['low_stable']>=6 and pool['margin']>0 and min(a['margin'],b['margin'])>=-1
    return dict(passed=passed,cpu=cpu,scores=scores,max_error=max(v['error'] for v in rows),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,v in d['scores'].items():
        print(k,v[2],[z['margin'] for z in v])
    print(d['passed'],d['cpu'],d['max_error'])
