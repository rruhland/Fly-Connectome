"""CL349. Verify continuous history, directly reissued commands and native events."""
from collections import Counter
from pathlib import Path
import numpy as np
from . import center_panel_replay as replay,unassisted_score as audit,active_attribution_score as earlier
from .center_panel import ROOT,ROLES,allocation,deck_for,digest,_read,_write


def statistics(games):
    d = audit.summary(games)
    d.pop('passes')
    d['blocks'] = [sum(d['scores'][i:i+6]) for i in range(0,24,6)]
    d['max'] = max(d['scores'])
    d['endings'] = dict(Counter(g['points'][-1]['terminal']['reason'] for g in games))
    d['restarts'] = [dict(i=i,reason=p['reason'],count=p['closing_count'],next=q['opening_count'])
                     for i,g in enumerate(games) for p,q in zip(g['points'],g['points'][1:])]
    assert all(p['count']==p['next'] for p in d['restarts'])
    shots = [r for g in games for r in audit.breakdown(g) if r['leg']]
    misses = sum(r['reason']=='opponent_miss' for r in d['restarts'])
    assert len(shots)+misses==d['total']
    def extent(key):
        x = np.array([r['ball'][key] for r in shots])
        if x.ndim>1:
            x = np.linalg.norm(x,axis=1)
        return np.percentile(x,[0,25,50,75,100]).tolist() if len(x) else []
    d['ranges'] = {k:extent(k) for k in ('x','depth','pace','angle','rise','spin')}
    d['opponent_misses'] = misses
    d['paid_per_offer'] = d['total']/d['coverage'][1]
    return d


def contrast(games,other,matched):
    rows = []
    for i,(a,b) in enumerate(zip(games,other,strict=True)):
        diff = earlier.first(a,b)
        if matched and i==0 and diff is not None:
            assert diff[0]>0 or diff[1]>=a['requests'][1]['tick']==b['requests'][1]['tick']
        rows.append(dict(id=a['points'][0]['card']['id'],online=a['returns'],other=b['returns'],first=diff,
                         delta=a['returns']-b['returns']))
    gain = [r['delta'] for r in rows]
    saved = [r['id'] for r in rows if r['online'] and not r['other']]
    lost = [r['id'] for r in rows if not r['online'] and r['other']]
    halves = [sum(gain[:12]),sum(gain[12:])]
    without = sum(gain)-max(0,max(gain))
    passes = (min(halves)>0 and without>0 and len(saved)>=len(lost) and
              np.median([r['online'] for r in rows])>=2)
    return dict(passed=bool(passes),delta=sum(gain),halves=halves,without_best=without,saved=saved,displaced=lost,
                lengthened=sum(v>0 for v in gain),shortened=sum(v<0 for v in gain),rows=rows)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    files = {Path(__file__),Path(replay.__file__),Path(earlier.__file__),Path(audit.__file__),
             Path(audit.timing.__file__),Path(audit.audit.__file__)}
    arm = body.Arm()
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    deck = deck_for(files)
    allocation.check(deck,files)
    sources = _read(ROOT/'sources.json.gz')
    assert all(digest(k)==v for k,v in sources.items())
    series = {}
    cpu = 0.
    for i,role in enumerate(ROLES):
        paths = (ROOT/role/f'live-{i}.json.gz',ROOT/role/f'replay-{i}.json')
        files.update(paths)
        d,proof = map(_read,paths)
        assert d['role']==role
        for check in (d,proof):
            assert all(digest(k)==v for k,v in check['pins'].items())
            cpu += check['cpu']
        replay.check(arm,d,deck,ready)
        for g,cases in zip(d['games'],proof['proofs'],strict=True):
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            for p,c in zip(g['points'],cases,strict=True):
                assert w.digest_json(p['events'])==c['events']
                assert w.digest_json(p['placements'])==c['placements']
                assert c['count']['closing']==p['closing_count']
            assert g['returns']==g['points'][-1]['closing_count']
        series[role] = d['games']
    stats = {k:statistics(v) for k,v in series.items()}
    assert not any(stats['frozen']['histories'])
    for k in ('center','original'):
        assert min(np.diff(stats[k]['histories']))>=0 and max(stats[k]['histories'])>0
    contrasts = {k:contrast(series['center'],series[k],k=='frozen') for k in ROLES[1:]}
    return dict(cpu=cpu,stats=stats,contrasts=contrasts,
               pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'])
    for k,v in d['stats'].items():
        print(k,v['scores'],v['total'],v['zeros'],v['median'],v['max'],v['endings'])
    for k,v in d['contrasts'].items():
        print(k,{m:y for m,y in v.items() if m!='rows'})
