"""CL295. Factor early setting knowledge and late correction."""
from pathlib import Path
from . import drive_surface_trials as trial
from .drive_surface_trials import ROOT,digest,_read,_write


def load(files):
    data = []
    cpu = 0.
    for setting in range(4):
        path = ROOT/f'setting-{setting}.json'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        records = d['rows']
        cpu += d['cpu']
        if data:
            assert limits==d['limits']
            for r,s in zip(records,data[0],strict=True):
                for k in ('launch','panel','h','u'):
                    assert r[k]==s[k]
        else:
            limits = d['limits']
        data.append(records)
    for g,h in ((0,1),(2,3)):
        for a,b in zip(data[g],data[h],strict=True):
            assert a['q']==b['q']
    for g,h in ((0,2),(1,3)):
        for a,b in zip(data[g],data[h],strict=True):
            assert a['measurement']==b['measurement']
    return data,limits,cpu


def scores(rows,i,j):
    def wins(g):
        return sum(r['award'][i][j][0] for r in g)
    return dict(legal=wins(rows),stable=sum(all(r['award'][i][j]) for r in rows),
                hit=sum(r['hit'][i][j] for r in rows),
                groups=[wins([r for r in rows if r['panel']==g]) for g in range(3)],
                saved=sum(r['award'][i][j][0] and not r['award'][0][0][0] for r in rows),
                lost=sum(not r['award'][i][j][0] and r['award'][0][0][0] for r in rows))


def report():
    files = {Path(__file__),Path(trial.__file__),ROOT/'PROTOCOL.md'}
    data,_,cpu = load(files)
    results = []
    for s,rows in enumerate(data):
        assert len(rows)==len({r['launch'] for r in rows})==40
        moves = dict(original=(0,0),surface=(s&1,s&1),drive=(s&2,s&2),early=(s,s),
                   late=(0,s),late_drive=(s&1,s),late_surface=(s&2,s),wrong_drive=(s^2,s),
                   wrong_surface=(s^1,s),wrong=(s^3,s))
        results.append({k:scores(rows,*v) for k,v in moves.items()})
    joint = results[3]
    better = [k for k in ('early','late','late_drive','late_surface') if all(
             a>b for a,b in zip(joint[k]['groups'],joint['original']['groups'],strict=True))]
    drive = max(results[s]['early']['legal']-results[s]['surface']['legal'] for s in (2,3))
    surface = max(results[s]['early']['legal']-results[s]['drive']['legal'] for s in (1,3))
    return dict(passed=bool(better) and min(drive,surface)>=2,better=better,drive=drive,surface=surface,
                scores=results,cpu=cpu,branches=sum(r['branches'] for g in data for r in g),
                margin=min(r['margin'] for g in data for r in g if r['margin'] is not None),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k not in ('pins','scores')})
    for k in d['scores'][0]:
        print(k,[(p[k]['legal'],p[k]['stable'],p[k]['groups']) for p in d['scores']])
