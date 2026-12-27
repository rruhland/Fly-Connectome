"""CL1790. Exact public action and learning audits and first-divergence contrasts."""
import json
from pathlib import Path
import sys

import numpy as np

from . import fresh_effort as job, stroke_replication_score as calibrate
from . import center_panel_score as stats, timing_motion as local
from .fresh_effort import cpu, read, pins, policy, audit, ROLES, ROOT

RESULT = ROOT/'results.json'


def history(games, role, old, bank):
    reader = policy.Timing(policy.practice(old, bank), role)
    shadow = policy.Timing(reader.prior, 'fixed' if role=='update' else 'update')
    rows = []
    for i,g in enumerate(games):
        obs = [o for p in g['points'] for o in p['obs']]
        for j,r in enumerate(g['requests']):
            l = r['revision'].get('effort')
            if l is None:
                continue
            first = r['tick']-l['lead']
            packet = obs[first][1]
            assert packet == l['packet'] and packet[4]<-.85
            estimate = reader.choose(packet)
            assert l['n']==len(reader.pairs) and l['early']==reader.early(estimate)
            np.testing.assert_array_equal(estimate,l['expected'])
            target = policy.waiting(bank,np.asarray(r['choice']['f']))
            np.testing.assert_array_equal(target,l['target'])
            other = shadow.choose(packet)
            rows.append(dict(game=i,request=j,n=l['n'],early=l['early'],shadow=shadow.early(other),
                truth=reader.early(target),estimate=float(np.linalg.norm(estimate)),
                wanted=float(np.linalg.norm(target)),alternate=float(np.linalg.norm(other))))
            for m in (reader,shadow):
                m.observe(packet,target)
    return dict(rows=rows,final=len(reader.pairs),early=sum(r['early'] for r in rows),
                switched=sum(r['early']!=r['shadow'] for r in rows),
                wrong=sum(r['early']!=r['truth'] for r in rows),
                shadow_wrong=sum(r['shadow']!=r['truth'] for r in rows))


def first(a,b):
    offset = 0
    for j,(p,q) in enumerate(zip(a['points'],b['points'])):
        assert all(p[k]==q[k] for k in ('card','shot','opening_count'))
        t = next((k for k,(x,y) in enumerate(zip(p['actions'],q['actions'])) if x!=y),None)
        if t is None:
            assert all(p[k]==q[k] for k in ('obs','actions','events','placements'))
            offset += len(p['actions'])
            continue
        assert p['obs'][:t+1]==q['obs'][:t+1]
        leg = sum(o[0] for o in p['obs'][:t+1])-1
        assert leg>=0
        u,v = [pt['placements']['delivered'][leg] for pt in (p,q)]
        assert all(u[k]==v[k] for k in ('far_contact','near_bounce'))
        won = [bool(f['near_landed']) for f in (u,v)]
        k = sum(len(x['placements']['delivered']) for x in a['points'][:j])+leg
        x,y = [g['requests'][k] for g in (a,b)]
        assert x['tick']==y['tick'] and x['choice']['f']==y['choice']['f']
        decisions = [m['revision'].get('effort',{}).get('early',False) for m in (x,y)]
        gains = [m['revision']['gain'] for m in (x,y)]
        before = offset+t<x['tick']
        if before:
            assert decisions[0]!=decisions[1]
        else:
            assert gains[0]!=gains[1] and decisions[0]==decisions[1]
        return dict(point=j,tick=t,leg=leg,early=decisions,preparation=before,gains=gains,
                    won=won,direct=int(won[0])-int(won[1]))
    assert len(a['points'])==len(b['points']) and a['returns']==b['returns']
    return None


def compare(update,control):
    rows = []
    buckets = {w:([],[]) for w in local.WINDOWS}
    for i,(a,b) in enumerate(zip(update,control,strict=True)):
        r = first(a,b)
        rows.append(dict(i=i,delta=a['returns']-b['returns'],change=r))
        if not r:
            continue
        p,q = [g['points'][r['point']] for g in (a,b)]
        spans = local.intervals(p,q,r['tick'],r['leg'])
        for w,span in spans.items():
            for group,pt in zip(buckets[w],(p,q),strict=True):
                group.append(local.clip(pt,span))
        r['intervals'] = spans
    windows = {w:[local.motion(v) for v in groups] for w,groups in buckets.items() if groups[0]}
    delta = [r['delta'] for r in rows]
    changes = [r['change'] for r in rows if r['change']]
    return dict(rows=rows,net=sum(delta),trim=sum(delta)-max(0,max(delta)),
                longer=sum(d>0 for d in delta),shorter=sum(d<0 for d in delta),
                first_won=sum(r['direct']>0 for r in changes),first_lost=sum(r['direct']<0 for r in changes),
                timing=sum(r['preparation'] for r in changes),optical=sum(not r['preparation'] for r in changes),
                windows=windows)


def decision(data,effects):
    x = data['update']
    gates = dict(opening=x['zeros']<=1)
    for role,y in data.items():
        if role=='update':
            continue
        gates[role+'_median'] = x['median']>y['median'] if role=='original' else x['median']>=y['median']
        gates[role+'_trim'] = effects[role]['trim']>0
        gates[role+'_zeros'] = x['zeros']<=y['zeros']
        for k in ('jerk','absolute','rapid_rate'):
            gates[role+'_'+k] = x['motion']['measured'][k]<=y['motion']['measured'][k]
    return dict(gates=gates,advance=all(gates.values()))


def report(n=24):
    from . import intercept_games as study, forecast_competition as replay
    from scripts.experimental import tt549_signed_onset as env
    from scripts.experimental.tt4_transfer_trial import _read
    start = cpu()
    deck,old,locked = job.roster()
    ready = _read(env.S.C.NEAR.source.PLAN)['ready']
    files = {Path(__file__),*map(Path,locked),*[Path(m.__file__) for m in
        (calibrate,stats,stats.audit,stats.audit.timing,stats.audit.audit,local,replay)]}
    series, data = {},{}
    with study.context():
        for role in ROLES:
            a = job.player(role,old)
            games = series[role] = []
            for i,card in enumerate(deck['assessment'][:n]):
                file = job.path(role,i)
                files.add(file)
                d = read(file)
                assert d['ready']==ready and d['deck']==str(job.DECK)
                g = d['game']
                assert g['points'][0]['card']==card
                a.begin((-1,1)[i%2])
                job.resume(a,role,i,ready,locked)
                games.append(g)
            trace = calibrate.audit(games,'carry',None,0)
            checks = [audit.judge(g) for g in games]
            s = data[role] = stats.statistics(games)
            s.update(optical=trace,cpu=d['cpu'],motion=audit.motion(games),
                replies=s['later'][0]/s['total'],fallback=sum(k['fallback'] for k in checks))
            for m in s['motion'].values():
                m['absolute'] = m['jerk']*m['rms']
            if role!='original':
                s['learning'] = history(games,role,old,a.player.acquired)
                assert s['learning']['final']==d['after']['lessons']
            print(role,s['scores'],s['total'],s['median'],s['zeros'],flush=True)
    effects = {k:compare(series['update'],v) for k,v in series.items() if k!='update'}
    return dict(data=data,effects=effects,**decision(data,effects),pins=pins(files),audit_cpu=cpu()-start)


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    result = report()
    buf = json.dumps(result,allow_nan=False,default=lambda v:v.tolist())
    with RESULT.open('x') as f:
        f.write(buf+'\n')
    print(result['gates'])
