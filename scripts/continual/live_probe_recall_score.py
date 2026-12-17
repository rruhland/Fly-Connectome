"""CL392. Include the original driver and independent replay checks before scoring."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import live_probe_recall as run,active_switch_score as check
from .live_probe_recall import ROOT,_read,_write,digest


def paired(a,b):
    assert len(a)==len(b)
    rows = []
    for u,v in zip(a,b,strict=True):
        assert u['complete'] and v['complete']
        assert check.opening(u)==bool(u['returns']) and check.opening(v)==bool(v['returns'])
        rows.append(dict(id=u['points'][0]['card']['id'],delta=u['returns']-v['returns'],
                   opening=int(bool(u['returns']))-int(bool(v['returns']))))
    diff = sum(r['delta'] for r in rows)
    saved = [r['id'] for r in rows if r['opening']==1]
    lost = [r['id'] for r in rows if r['opening']==-1]
    return dict(remembered=sum(g['returns'] for g in a),current=sum(g['returns'] for g in b),
               first=[sum(bool(g['returns']) for g in games) for games in (a,b)],
               rows=rows,gain=diff,margin=diff-max([0]+[r['delta'] for r in rows]),
               net=len(saved)-len(lost),saved=saved,lost=lost)


def assess(panels):
    return (all(p['initial']['gain']>0 and p['initial']['net']>0 for p in panels)
        and sum(len(p['ordinary']['lost']) for p in panels)<=1
        and all(sum(p['return'][k] for p in panels)>0 for k in ('net','gain')))


def verify(a,b):
    for i,(u,v) in enumerate(zip(a,b,strict=True)):
        assert u['history']==v['history']==1
        if i==0:
            assert u['requests']==v['requests']
            for p,q in zip(u['points'],v['points'],strict=True):
                assert {k:w for k,w in p.items() if k!='times'}=={k:w for k,w in q.items() if k!='times'}
        for g in (u,v):
            assert g['requests'][0]['tick']>32
            assert all(r['history']==1 for r in g['requests'])
            probe = run.memory.capture.short_commands() if i else run.memory.source.probe.commands()
            p = g['points'][0]
            np.testing.assert_array_equal(p['issued'][:33],probe[:33])
            for p,q in zip(g['points'],g['points'][1:]):
                assert p['closing_count']==q['opening_count']
            assert g['returns']==g['points'][-1]['closing_count']


def report():
    with run.context(),patch.object(check,'ROOT',ROOT):
        d = check.report()
    for f in (Path(__file__),Path(check.__file__)):
        d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
    games = [_read(ROOT/f'live-{i}.json.gz')['games'] for i in range(4)]
    paired_panels = []
    for i in (0,1):
        a,b = games[i],games[i+2]
        assert len(a)==len(b)==16
        verify(a,b)
        paired_panels.append({k:paired(a[s],b[s]) for k,s in [('initial',slice(1,8)),
                   ('ordinary',slice(8,12)),('return',slice(12,16)),('all',slice(None))]})
    d.pop('passed')
    d.update(paired=paired_panels,passed=assess(paired_panels))
    d['reserves'] = [[(p['reason'],p['closing_count'],q['opening_count']) for g in group for p,q in
                    zip(g['points'],g['points'][1:])] for group in games]
    return d


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for p in d['paired']:
        for k,v in p.items():
            print(k,*(v[key] for key in ('remembered','current','first','saved','lost','margin')))
    print(d['passed'],d['cpu'],d['reserves'])
    for k in ('online','frozen'):
        p = d['pooled'][k]
        print(k,*(p[v] for v in ('total','median','zeros','first','later','policy','loop')))
