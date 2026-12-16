"""CL351. Score independent games and verify material at physical contacts."""
from collections import Counter
from pathlib import Path
from itertools import groupby
import numpy as np
from . import active_surfaces_replay as replay,center_panel_score as base
from .active_surfaces import ROOT,ROLES,LEVELS,deck_for,digest,_read,_write


def blocks(games):
    results = []
    for level,pairs in groupby(zip(LEVELS,games,strict=True),lambda x:x[0]):
        block = [g for _,g in pairs]
        shots = [s for g in block for s in base.audit.breakdown(g)]
        results.append(dict(level=level,returns=sum(g['returns'] for g in block),starts=len(block),
            n=len(shots),hit=sum(s['contact'] for s in shots),openings=sum(g['returns']>0 for g in block),
            first=shots[0]['legal'],second=shots[1]['legal'],later=sum(s['legal'] for s in shots[2:])))
    return results


def evidence(games):
    mismatch = []
    count = 0
    ratios = {str(k):[] for k in set(LEVELS)}
    for i,g in enumerate(games):
        for p in g['points']:
            assert len(p['damping'])==len(p['actions'])
            for e in p['events']:
                if e['kind']!='bounce':
                    continue
                count += 1
                level = LEVELS[i] if e['ball'][1]<0 else 24
                measured = p['damping'][e['step']-1]
                if measured!=level:
                    mismatch.append([i,e['step'],level,measured])
                if e['ball'][1]<0:
                    sep = next((z for z in p['events'] if z['kind']=='separation' and
                            z.get('collider')=='table' and 0<=z['time']-e['time']<.06),None)
                    if sep is not None and e['incoming'][2]<-.2:
                        ratios[str(measured)].append(sep['velocity'][2]/-e['incoming'][2])
    return dict(count=count,mismatch=mismatch,observed={k:[len(v),float(np.median(v)) if v else None]
                                                       for k,v in ratios.items()})


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    files = {Path(__file__),Path(replay.__file__),Path(base.__file__),Path(base.earlier.__file__),
             Path(base.audit.__file__),Path(base.audit.timing.__file__),Path(base.audit.audit.__file__)}
    arm = body.Arm()
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    decks = [deck_for(i,files) for i in (0,1)]
    prev = ROOT.parent/'cl350_error_archive'/'results.json'
    files.add(prev)
    used = {r['launch'] for r in _read(prev)['sessions'][0]}
    assert len({r['id'] for d in decks for r in d['assessment'][:8]}-used)==16
    stats = {}
    games = {}
    cpu = 0.
    for i,role in enumerate(ROLES):
        paths = (ROOT/role/f'live-{i}.json.gz',ROOT/role/f'replay-{i}.json')
        files.update(paths)
        d,proof = map(_read,paths)
        assert d['role']==role
        for check in (d,proof):
            assert all(digest(k)==v for k,v in check['pins'].items())
            cpu += check['cpu']
        replay.check(arm,d,decks,ready)
        for g,cases in zip(d['games'],proof['proofs'],strict=True):
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            for p,c in zip(g['points'],cases,strict=True):
                assert w.digest_json(p['events'])==c['events']
                assert w.digest_json(p['placements'])==c['placements']
                assert c['count']['closing']==p['closing_count']
            assert g['returns']==g['points'][-1]['closing_count']
        gs = games[role] = d['games']
        s = stats[role] = base.statistics(gs)
        s.pop('blocks')
        s['epochs'] = blocks(gs)
        s['damping'] = evidence(gs)
        s['totals'] = {str(k):sum(b['returns'] for b in s['epochs'] if b['level']==k) for k in set(LEVELS)}
    comparisons = {}
    for role in ROLES[1:]:
        d = base.contrast(games['last'],games[role],role!='fixed')
        for key in ('passed','halves'):
            d.pop(key)
        comparisons[role] = d
    test,frozen = stats['last'],stats['frozen']
    tests = dict(total=all(test['total']>stats[k]['total'] for k in ROLES[1:]),
              both=all(test['totals'][k]>frozen['totals'][k] for k in ('53','65')),
              retain=test['totals']['24']>=frozen['totals']['24']-1,
              robust=comparisons['frozen']['without_best']>0,
              material=all(not s['damping']['mismatch'] for s in stats.values()))
    return dict(cpu=cpu,tests=tests,passed=all(tests.values()),stats=stats,comparisons=comparisons,
               pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['tests'])
    for k,v in d['stats'].items():
        print(k,v['scores'],v['total'],v['zeros'],v['median'],v['totals'],v['damping'])
