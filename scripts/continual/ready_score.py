"""CL289. Separate recognition, motion transfer, and ordinary recovery costs."""
from pathlib import Path
from . import ready_trials as trial
from .ready_trials import ROOT,digest,_read,_write


def summary(rows):
    low = [r for r in rows if r['low']]
    original = sum(r['original'] for r in rows)
    scores = {}
    for k in ('base','played'):
        saved = [r for r in rows if r[k]['award'][0] and not r['original']]
        lost = [r for r in rows if r['original'] and not r[k]['award'][0]]
        net = len(saved)-len(lost)
        scores[k] = dict(won=original+net,net=net,stable=sum(all(r[k]['award']) for r in rows),
                      invalid=sum('invalid' in r[k] for r in rows),touch=sum(r[k]['hit'] for r in rows),
                      saved=len(saved),lost=len(lost),low_won=sum(r[k]['award'][0] for r in low),
                      low_stable=sum(all(r[k]['award']) for r in low))
    choices = [v for r in low for v in r['options'].values()]
    return dict(n=len(rows),low=len(low),selected=sum(r['selected'] for r in rows),
              recognized=sum(r['selected'] for r in low),original=original,
              options=len(choices),transfer=sum(v['award'][0] for v in choices),
              stable=sum(all(v['award']) for v in choices),
              any_legal=sum(any(v['award'][0] for v in r['options'].values()) for r in low),
              any_stable=sum(any(all(v['award']) for v in r['options'].values()) for r in low),**scores)


def report():
    files = {Path(__file__),Path(trial.__file__),ROOT/'PROTOCOL.md'}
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
    for r in rows:
        assert r['launch'] not in (r['source'],r['fallback'])
        assert str(r['launch']) not in r['options']
        assert len(r['options'])==(10 if r['low'] else 0)
        if not r['selected']:
            assert r['played']==r['base']
        elif r['low']:
            assert r['played']==r['options'][str(r['source'])]
    scores = [summary(x) for x in (*data,rows)]
    passed = min(v['played']['net'] for v in scores[:2])>0 and scores[2]['played']['low_stable']>=4
    return dict(passed=passed,scores=scores,cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['passed'],d['cpu'])
    for row in d['scores']:
        print(row)
