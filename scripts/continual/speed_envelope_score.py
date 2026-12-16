"""CL354. Compare the same fitted poses at four levels of assumed mobility."""
from pathlib import Path
import numpy as np
from . import speed_envelope as job
from .speed_envelope import ROOT,ROLES,digest,_read,_write


def summarize(rows):
    result = {}
    for role in ROLES:
        fits = [r['fits'][role] for r in rows]
        result[role] = dict(n=len(rows),passed=sum(k['ok'] for k in fits),
                 positive_shoulder=sum(k['q'][1]>0 for k in fits),
                 medians={key:float(np.median([k[key] for k in fits]))
                    for key in ('offset','axial','angle','speed','need','excess','depth','sink')})
    return result


def report():
    files = {Path(__file__),Path(job.__file__)}
    rows = []
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json'
        files.add(path)
        data = _read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        rows.extend(data['rows'])
    assert len(rows)==40 and len({(r['group'],r['launch']) for r in rows})==40
    opened = [r for r in rows if r['group']=='opening']
    earned = [r for r in rows if r['group']=='earned']
    stable = [r for r in earned if r['stable']]
    assert len(opened)==12 and len(stable)==20
    groups = dict(opening=opened,earned=earned,stable=stable)
    groups.update({str(k):[r for r in opened if r['level']==k] for k in (53,65)})
    scores = {k:summarize(v) for k,v in groups.items()}
    violations = []
    for r in rows:
        for parent,child in [('pose','free'),('pose','travel'),('free','drive'),('travel','drive')]:
            if r['fits'][child]['ok'] and not r['fits'][parent]['ok']:
                violations.append([r['launch'],parent,child])
    ok = {k:d['drive']['passed'] for k,d in scores.items()}
    passed = ok['opening']>=6 and min(ok['53'],ok['65'])>=2 and ok['stable']>=.7*len(stable)
    return dict(cpu=cpu,passed=passed,violations=violations,scores=scores,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,v in d['scores'].items():
        print(k,*[v[name]['passed'] for name in ROLES])
    print(d['scores']['opening'],d['violations'],d['passed'],d['cpu'])
