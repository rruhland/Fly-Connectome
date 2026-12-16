"""CL341. Paired complete streaks under each independently changing history."""
from collections import Counter
from pathlib import Path
import numpy as np
from . import long_attribution_replay as replay,unassisted_score as audit,active_attribution_score as prior
from .long_attribution import ROOT,ROLES,digest,_read,_write


def compare(a,b):
    saved,lost = [],[]
    rows = []
    for i,(g,h) in enumerate(zip(a,b,strict=True)):
        launch = g['points'][0]['card']['id']
        diff = prior.first(g,h)
        if i%16==0 and diff is not None:
            assert len(g['requests'])>=2 and len(h['requests'])>=2
            assert diff[0]>0 or diff[1]>=g['requests'][1]['tick']==h['requests'][1]['tick']
        if bool(g['returns'])!=bool(h['returns']):
            (saved if g['returns'] else lost).append(launch)
        estimate = lambda x:x['requests'][0]['estimate']
        rows.append(dict(launch=launch,first=diff,delta=g['returns']-h['returns'],
                         separate=estimate(g),other=estimate(h)))
    gains = [r['delta'] for r in rows]
    return dict(saved=saved,displaced=lost,delta=sum(gains),without_best=sum(gains)-max(0,max(gains)),
                lengthened=sum(x>0 for x in gains),shortened=sum(x<0 for x in gains),rows=rows)


def block(series):
    stats = {}
    for k,v in series.items():
        s = stats[k] = audit.summary(v)
        s.pop('passes')
        s['endings'] = dict(Counter(g['points'][-1]['terminal']['reason'] for g in v))
        s['opponent_misses'] = sum(p['reason']=='opponent_miss' for g in v for p in g['points'])
        s['continuations'] = sum(len(g['points'])-1 for g in v)
        s['max'] = max(s['scores'])
        if k!='separate':
            s['contrast'] = compare(series['separate'],v)
    return stats


def criterion(pooled,panels):
    return dict(total=all(pooled[k]['contrast']['delta']>0 for k in ROLES[1:]),
        replication=all(p['original']['contrast']['delta']>0 for p in panels),
        openings=pooled['separate']['zeros']<=min(pooled[k]['zeros'] for k in ('original','frozen')))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    files = {Path(__file__),Path(replay.__file__),Path(prior.__file__),Path(audit.__file__),
             Path(audit.timing.__file__),Path(audit.audit.__file__)}
    arm = body.Arm()
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    decks = [replay.job.deck_for(i,files) for i in (0,1)]
    assert len({c['id'] for d in decks for c in d['assessment']})==32
    all_games = {}
    cpu = 0.
    for index,role in enumerate(ROLES):
        games = all_games[role] = []
        for panel,deck in enumerate(decks):
            n = (2*index+panel)%4
            src = ROOT/role/f'live-{n}.json.gz'
            proof = ROOT/role/f'replay-{n}.json'
            files.update((src,proof))
            live,checks = _read(src),_read(proof)
            for d in (live,checks):
                assert all(digest(k)==v for k,v in d['pins'].items())
                cpu += d['cpu']
            assert (live['role'],live['panel'])==(role,panel)
            replay.check(arm,live,deck,ready)
            for g,cases in zip(live['games'],checks['proofs'],strict=True):
                assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
                for p,c in zip(g['points'],cases,strict=True):
                    assert w.digest_json(p['events'])==c['events'] and w.digest_json(p['placements'])==c['placements']
                    assert c['count']['closing']==p['closing_count']
                assert g['returns']==g['points'][-1]['closing_count']
            games.extend(live['games'])
    panels = [block({k:g[i:i+16] for k,g in all_games.items()}) for i in (0,16)]
    pooled = block(all_games)
    gates = criterion(pooled,panels)
    return dict(cpu=cpu,panels=panels,pooled=pooled,gates=gates,passed=all(gates.values()),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['gates'])
    for k,v in d['pooled'].items():
        print(k,[p[k]['total'] for p in d['panels']],v['total'],v['zeros'],v['median'],v['max'],v['endings'])
        if 'contrast' in v:
            print({q:z for q,z in v['contrast'].items() if q!='rows'})
