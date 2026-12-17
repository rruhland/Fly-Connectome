"""CL396. Exact reissue, opening prefix checks, intervention and switching costs."""
from pathlib import Path
from unittest.mock import patch
from . import live_axis as run,active_switch_score as check,live_probe_recall_score as previous
from .live_axis import ROOT,_read,_write,digest


def flat(game,key):
    return [v for p in game['points'] for v in p[key]]


def verify(a,b):
    for u,v in zip(a,b,strict=True):
        assert u['points'][0]['card']==v['points'][0]['card']
        t = u['requests'][0]['tick']
        assert v['requests'][0]['tick']==t
        n = t+run.memory.CUT
        assert flat(u,'obs')[:n+1]==flat(v,'obs')[:n+1]
        assert flat(u,'issued')[:n]==flat(v,'issued')[:n]


def evidence(games,carry):
    n = 0
    times = []
    for g in games:
        records = flat(g,'times')
        for r in g['requests']:
            assert r['history']==n
            assert r['revision']==r['tick']+run.memory.CUT
            times.append(records[r['revision']][1])
            n += int(carry)
        assert g['history']==n
        for p,q in zip(g['points'],g['points'][1:]):
            assert p['closing_count']==q['opening_count']
        assert g['returns']==g['points'][-1]['closing_count']
    return check.audit.timing.latency(times)


def stages(a,b):
    verify(a,b)
    return {k:previous.paired(a[s],b[s]) for k,s in [('first',slice(1)),('initial',slice(1,8)),
                       ('ordinary',slice(8,12)),('return',slice(12,16)),('all',slice(None))]}


def report():
    with run.context(),patch.object(check,'ROOT',ROOT):
        d = check.report()
    files = {Path(__file__),Path(check.__file__),Path(previous.__file__),Path(run.__file__)}
    games = [_read(ROOT/f'live-{i}.json.gz')['games'] for i in range(4)]
    paired,frozen,cold = [],[],[]
    for i in (0,1):
        a,b = games[i],games[i+2]
        path = run.trial.ROOT/f'live-{i+2}.json.gz'
        files.add(path)
        c = _read(path)['games']
        assert len(a)==len(b)==len(c)==16
        assert a[0]['requests'][0]['mapping']==b[0]['requests'][0]['mapping']
        paired.append(stages(a,b))
        frozen.append(stages(a,c))
        cold.append(stages(b,c))
    for f in files:
        d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
    d.update(paired=paired,against_frozen=frozen,current_vs_frozen=cold,passed=previous.assess(paired),
             revision=[evidence(g,i<2) for i,g in enumerate(games)])
    return d


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for group in ('paired','against_frozen'):
        for p in d[group]:
            for k,v in p.items():
                print(group,k,*(v[key] for key in ('remembered','current','first','saved','lost','margin')))
    print(d['passed'],d['cpu'],d['revision'])
    for k in ('online','frozen'):
        p = d['pooled'][k]
        print(k,*(p[v] for v in ('total','median','zeros','first','later','policy','loop')))
