"""CL275. Count displaced wins and remove the most favorable launch."""
from collections import Counter
from pathlib import Path
from . import shared_trials as job
from .shared_trials import ROOT,ROLES,digest,_read,_write


def score(rows,role):
    saved,lost,stable,invalid = [],[],[],[]
    balance = Counter()
    for r in rows:
        k = [r['launch'],r['index'][2]]
        old = r['trials']['stock']['award'][0]
        trial = r['trials'][role]
        new = trial['award'][0]
        if 'invalid' in trial:
            invalid.append(k)
        if old and not new:
            lost.append(k)
        if not old and new:
            saved.append(k)
            if all(trial['award']):
                stable.append(k)
        balance[k[0]] += int(new)-int(old)
    margin = sum(balance.values())
    return dict(saved=saved,stable=stable,lost=lost,invalid=invalid,
                margin=margin,omit_best=margin-max([0,*balance.values()]))


def report():
    src = ROOT/'trials.json'
    d = _read(src)
    assert all(digest(k)==v for k,v in d['pins'].items())
    files = {src,Path(job.__file__),Path(__file__)}
    rows = d['rows']
    assert len({tuple(r['index']) for r in rows})==len(rows)==9
    assert all(r['launch']!=r['donor'] for r in rows)
    outcomes = {}
    for role in ROLES:
        main = score([r for r in rows if r['panel']!=2],role)
        extra = score([r for r in rows if r['panel']==2],role)
        passed = (len({v[0] for v in main['stable']})>=3 and main['omit_best']>0
                  and not extra['lost'] and not extra['invalid'] and not main['invalid'])
        outcomes[role] = dict(main=main,extra=extra,passed=passed)
    return dict(outcomes=outcomes,cpu=d['cpu'],
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,v in d['outcomes'].items():
        print(k,v)
