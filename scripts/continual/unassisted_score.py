"""CL312. Match public reissues and native evidence and separate first strokes."""
from pathlib import Path
from math import atan2,degrees
import numpy as np
from . import unassisted_replay as replay,delivery_audit as audit,optical_servo_score as timing
from .unassisted_replay import game,ROOT,_read,_write,digest


def breakdown(g):
    rows = []
    for p in g['points']:
        paid = [e for e in p['events'] if e['kind']=='legal_return' and e['side']==1][1:]
        prior = None
        for j,d in enumerate(p['placements']['delivered']):
            b = d['near_bounce']
            s = audit.separation(p,'table',b)
            vx,vy,vz = s['velocity']
            v = dict(x=b['ball'][0],depth=-b['ball'][1],pace=-vy,angle=degrees(atan2(vx,-vy)),
                     rise=vz,spin=s['spin'])
            change = audit.transition(v,prior) if j else {}
            v['multi'] = change.get('multi',False)
            prior = v
            req = p['placements']['requested'][j]
            goal = g['requests'][len(rows)]['sign'] if len(rows)<len(g['requests']) else None
            side = (1 if paid[j]['location'][0]>=0 else -1) if j<len(paid) else 0
            assert (side!=0)==d['near_landed']
            rows.append(dict(launch=p['card']['id'],leg=j,legal=bool(side),contact=d['near_contact'] is not None,
                      target=side==goal,change=change,choice=req.get('selected_index'),ball=v))
    assert len(rows)==sum(p['offers'] for p in g['points'])
    assert sum(x['legal'] for x in rows)==g['returns']
    return rows


def summary(games):
    shots = [s for g in games for s in breakdown(g)]
    scores = [g['returns'] for g in games]
    groups = [[r for r in shots if (r['leg']>0)==i] for i in (0,1)]
    def counts(rows):
        return [len(rows),*[sum(r[k] for r in rows) for k in ('contact','legal','target')]]
    times = np.array([v for g in games for p in g['points'] for v in p['times']])
    changes = [r['change'] for r in groups[1]]
    result = dict(scores=scores,total=sum(scores),median=float(np.median(scores)),zeros=scores.count(0),
            complete=sum(g['complete'] for g in games),first=counts(groups[0]),later=counts(groups[1]),
            histories=[g['history'] for g in games],coverage=[sum(len(g['requests']) for g in games),len(shots)],
            choice=[r['choice'] for r in groups[1]],changes={k:sum(c[k] for c in changes) for k in
            (*audit.SCALES,'spin','multi','repeated')},loop=timing.latency(times[:,0]),policy=timing.latency(times[:,1]))
    result['passes'] = bool(result['zeros']<=1 and result['median']>=2 and result['complete']==len(games))
    return result


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    files = {Path(m.__file__) for m in (game,replay,timing,audit)}|{Path(__file__)}
    arm = body.Arm()
    stats,old = [],[]
    cpu = 0.
    for slot in range(4):
        path,proof = ROOT/f'live-{slot}.json.gz',ROOT/f'replay-{slot}.json'
        files.update([path,proof])
        d,j = _read(path),_read(proof)
        for f in (d,j):
            assert all(digest(k)==v for k,v in f['pins'].items())
            cpu += f['cpu']
        assert d['online']==(slot<2)
        protocol = game.source(slot%2)
        replay.reissue(arm,d,_read(protocol)['deck'],_read(w.G.S.C.NEAR.source.PLAN)['ready'])
        for g,check in zip(d['games'],j['proofs'],strict=True):
            for p,r in zip(g['points'],check,strict=True):
                assert w.digest_json(p['events'])==r['events'] and w.digest_json(p['placements'])==r['placements']
                assert r['count']['closing']==p['closing_count']
        stats.append(summary(d['games']))
        if slot<2:
            paths = sorted(protocol.parent.glob('fixed-*.json.gz'))
            files.update(paths)
            old.append([_read(f)['returns'] for f in paths])
    return dict(cpu=cpu,stats=stats,old=old,advance=all(x['passes'] for x in stats[:2]),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['old'],r['advance'])
    for x in r['stats']:
        print(*x.values())
