"""CL1673. Verify issued disturbances and compare with each player's own reference."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np

from . import inertial_release_score as base, pan_disturbance as run
from .pan_disturbance import ROOT, CASES, SIGNS, ROLES, COUNT, scoring


def reissue(rows, games, limits, starts):
    """Public policy replay with an independent check of the two intervention writes."""
    from . import intercept_games as study
    stride, lo, hi = limits
    with study.context():
        template = study.game.player(None, 'carry')
        for g in rows:
            i, sign = g['i'], g['sign']
            player = run.player(template,games,starts,i,g['role'],sign)
            t = receipts = 0
            target = None
            for p in g['points']:
                ref = np.array(games[i]['points'][0]['obs'][0][3])
                player.policy.point()
                paid = {e['step'] for e in p['events'] if e['kind']=='legal_return' and e['side']==1}
                for local, (o,u) in enumerate(zip(p['obs'],p['actions'],strict=True)):
                    receipt, x, q, expected = o
                    assert receipt == (local in paid) and np.array_equal(ref,expected)
                    raw = player.policy.step(receipt,x,np.array(q),ref)
                    receipts += int(receipt)
                    if receipt and receipts==2:
                        assert t==g['at'] and abs(raw[0])<1.e-12
                        target = ref[0]
                    if target is not None and t-g['at'] in (0,1):
                        desired = target+(sign*COUNT if t==g['at'] else 0.)
                        assert abs(ref[0]+stride[0]*u[0]-desired)<1.e-14
                        assert u[1:]==raw.tolist()[1:]+[0.]
                    else:
                        assert u==raw.tolist()+[0.]
                    assert np.max(abs(np.array(u)))<=.8
                    ref = np.clip(ref+stride*u[:5],lo,hi)
                    t += 1
            assert target is not None and g['requests']==player.requests
            assert g['history']==player.agent.player.memory.n and g['log']==player.log


def first_change(a,b,start,threshold):
    delta = np.max(abs(a-b),axis=1)
    return next((start+k for k,x in enumerate(delta) if x>threshold),None)


def readout(g, old, limits):
    """Post hoc swap at the second recovery. No change to the active score."""
    if len(g.get('log',[]))<2 or len(old.get('log',[]))<2:
        return None
    p = g['points'][0]
    log = g['log'][1]
    t = log['tick']
    if t!=old['log'][1]['tick'] or t>=len(p['obs']):
        return None
    if not all(r.get('recovery')==t for r in (g['requests'][1],old['requests'][1])):
        return None
    stride = limits[0]
    q = np.array([o[2] for o in p['obs'][t-2:t+1]])
    ref = np.array(p['obs'][t][3])
    home = np.array(p['obs'][0][3])
    commands = np.array(p['actions'][t-2:t])[:,:5]
    def plan(data):
        model = np.array(data['log'][1]['model'])
        return run.policy.release(q[-1],ref,home,np.diff(q,axis=0)/stride,commands,model,limits)[0]
    actual, swapped = plan(g),plan(old)
    stop = g['requests'][2]['tick'] if len(g['requests'])>2 else len(p['obs'])
    n = min(len(actual),stop-t)
    np.testing.assert_allclose(actual[:n],np.array(p['actions'][t:t+n])[:,:5],rtol=0,atol=1.e-12)
    delta = (actual[:n]-swapped[:n])*stride/COUNT
    return dict(t=t,observed_writes=n, peak_increment=float(abs(delta).max()),
                peak_reference=float(abs(np.cumsum(delta,axis=0)).max()))


def contrast(g, old, limits):
    t = g['at']
    run.match(g,old,t)
    p, b = g['points'][0], old['points'][0]
    assert p['card']==b['card'] and p['shot']==b['shot']
    for earlier in (p,b):
        assert any(e["kind"]=="legal_return" and e["step"]==t for e in earlier["events"])
    assert base.digest_json([e for e in p["events"] if e["step"]<=t])==base.digest_json(
        [e for e in b["events"] if e["step"]<=t])
    cue = base.cue(g)
    end = min(cue,base.cue(old))
    assert t+2 < end
    q, q0 = [np.array([o[2] for o in k['obs'][t:end+1]]) for k in (p,b)]
    assert len(q)==len(q0)==end+1-t
    obs = p['obs'][t+1][3][0]-b['obs'][t+1][3][0]
    assert abs(obs-g['sign']*COUNT)<1.e-12
    common = min(len(p['actions']),len(b['actions']))
    u, u0 = [np.array(k['actions'][t+2:common]) for k in (p,b)]
    separation = first_change(u,u0,t+2,1.e-10)
    optical = next((j for j in range(t+1,common) if p['obs'][j][1]!=b['obs'][j][1]),None)
    drift = base.shifts(b,p)
    assert drift and drift[0]==0.
    return dict(i=g['i'],uid=p['card']['id'],sign=g['sign'],role=g['role'],
                nominal=old['returns'],**base.judge(g),at=t,latency=cue-t,
                peak_pan_counts=float(np.max(abs(q[:,0]-q0[:,0]))/COUNT),
                cue_shift=cue-base.cue(old),cue_pose_gap=float(np.linalg.norm(q[-1]-q0[-1])),
                first_camera_change=optical, first_rate_change=separation, landings=drift,
                swap=readout(g,old,limits),
                opening=base.movement(p,g['requests'][0]['tick'],end),
                full=base.full_motion(g))


def evaluate(rows):
    pairs = {}
    for row in rows:
        pairs.setdefault((row['i'],row['sign']),{})[row['role']] = row
    matched = [v for v in pairs.values() if len(v)==len(ROLES)]
    results = {}
    for role in ROLES:
        chosen = [m[role] for m in matched]
        if not chosen:
            continue
        awards = [r['awards'] for r in chosen]
        nominal = [r['nominal'] for r in chosen]
        t = dict(awards=awards, total=sum(awards), nominal=nominal, compared_to_own=base.credit(nominal,awards),
                 at_depth={str(d):sum(n>=d for n in awards) for d in (1,2,3,4,8,30)},
                 endings=Counter(r['terminal'] for r in chosen), game=base.summary_motion([r['full'] for r in chosen]))
        for k in ('offers','fallback','partner_faults','contact'):
            t[k] = sum(r[k] for r in chosen)
        t['opening'] = {k:float(np.mean([np.sum(r['opening'][k]) for r in chosen]))
                        for k in chosen[0]['opening'] if k!='peak_speed'}
        results[role] = t
    controls = {}
    for role in ('original','rigid'):
        comparisons = []
        for (i, sign),m in pairs.items():
            if 'updating' not in m or role not in m:
                continue
            new, baseline = m['updating'],m[role]
            old_diff = new['nominal']-baseline['nominal']
            delta = new['awards']-baseline['awards']
            comparisons.append(dict(i=i,sign=sign,nominal=old_diff,delta=delta,
                verdict='tie' if not delta else 'untied' if old_diff==0 else 'reversed' if old_diff*delta<0 else 'persisted'))
        controls[role] = comparisons
    for group in pairs.values():
        assert len({r['at'] for r in group.values()})==1
    survived = all((CASES[0],sign) in pairs and len(pairs[CASES[0],sign])==3 and
        pairs[CASES[0],sign]['updating']['awards']>=30 and
        pairs[CASES[0],sign]['updating']['awards']>max(
            pairs[CASES[0],sign][r]['awards'] for r in ('original','rigid')) for sign in SIGNS)
    return dict(triples=len(matched), unmatched=len(rows)-3*len(matched),
                roles=results, head_to_head=controls, preserved=survived)


def report():
    assert scoring.digest(ROOT/'PROTOCOL.md')==run.LOCK
    data = run.read(run.OUT)
    assert all(scoring.digest(k)==v for k,v in data['pins'].items())
    files = {Path(__file__), Path(base.__file__), run.OUT}
    games, limits, starts, prior = run.archives(files)
    active = data['rows']
    planned = [(i,s,k) for i in CASES for s in SIGNS for k in ROLES]
    assert [(g['i'],g['sign'],g['role']) for g in active]==planned[:len(active)]
    reissue(active,games,limits,starts)
    rows = [contrast(g,prior[g['i'],g['role']],limits) for g in active]
    pins = {str(p.resolve().relative_to(Path.cwd())):scoring.digest(p) for p in files}
    return dict(rows=rows,summary=evaluate(rows),pins=pins)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    out = ROOT/'results.json'
    if out.exists():
        raise FileExistsError(out)
    result = report()
    out.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    for r in result['rows']:
        print(r['i'],r['sign'],r['role'],r['nominal'],r['awards'])
    print(result['summary']['preserved'])
