"""CL298. Compare visible-cue options against a single fixed program."""
from pathlib import Path
from . import visible_trials as trial
from .visible_trials import ROOT,digest,_read,_write


def load(files):
    data = []
    cpu = 0.
    for s in range(4):
        path = ROOT/f'setting-{s}.json'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        rows = d['rows']
        assert len(rows)==40
        if data:
            assert [r['launch'] for r in data[0]]==[r['launch'] for r in rows]
        data.append(rows)
        cpu += d['cpu']
    return data,cpu


def score(data,initial,choice,control):
    out = [0]*4
    groups = [0]*3
    gained = lost = touch = stable = correct = 0
    for setting,g in enumerate(data):
        for r in g:
            k = choice(setting,r)
            y = r['award'][initial][k]
            prev = r['award'][control][0][0]
            out[setting] += int(y[0])
            groups[r['panel']] += int(y[0])
            touch += int(r['hit'][initial][k])
            gained += int(y[0] and not prev)
            lost += int(not y[0] and prev)
            stable += int(all(y))
            correct += int(r['drive'][initial]==setting//2)
    return dict(legal=sum(out),settings=out,groups=groups,stable=stable,hit=touch,saved=gained,lost=lost,drive=correct)


def report():
    files = {Path(__file__),Path(trial.__file__),ROOT/'PROTOCOL.md'}
    data,cpu = load(files)
    def stay(setting,r):
        return 0
    control = max((0,1),key=lambda j:score(data,j,stay,0)['legal'])
    base = score(data,control,stay,control)
    result = {}
    passed = []
    for i,name in enumerate(('standard','muted','half')):
        result[name] = {k:score(data,i,choice,control) for k,choice in dict(stay=stay,
                        regular=lambda s,r:1,muted=lambda s,r:2,informed=lambda s,r:1+s%2,
                        wrong=lambda s,r:2-s%2).items()}
        test = result[name]['informed']
        if test['legal']>=base['legal']+4 and all(a>b for a,b in zip(test['groups'],base['groups'],strict=True)):
            passed.append(name)
    return dict(cpu=cpu,passed=passed,control=control,scores=result,branches=sum(r['branches'] for g in data for r in g),
          available=[sum(r['time'] is not None for r in g) for g in data],
          margin=min(r['margin'] for g in data for r in g if r['margin'] is not None),
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k not in ('pins','scores')})
    for k,g in d['scores'].items():
        for name,v in g.items():
            print(k,name,list(v.values()))
