"""CL110. Audit optical triggers, all prepared controls and complete paired games."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import live_windup as job,windup_trace as trace,live_impulse_score as old,central_precision as precision
from .live_windup import ROOT,ROLES,_read,_write,digest


def verify_point(point,z,role,F,bank,limits,amounts):
    records = []
    for k,w in enumerate(point['windows']):
        log = w.get('anticipation',[])
        if not w.get('outgoing'):
            assert not log
            continue
        start = w['outgoing'][0][0]
        following = k+1<len(point['windows'])
        end = point['windows'][k+1]['t'] if following else len(point['actions'])
        assert [r[0] for r in log]==list(range(start,end))
        trigger = goal = None
        for t,x,ref,active in log:
            np.testing.assert_allclose(ref,z[t,14:19],atol=1.e-10,rtol=0.)
            if trigger is None and x is not None and x[4]<-.85 and (x[1]+.45)/-x[4]<=.15:
                trigger = t
                goal = job.early.windup(F,x,bank,amounts[k+1] if following else amounts[k],limits)
            assert active==(trigger is not None)
            if active and role=='immediate':
                assert following
                u = np.r_[np.clip((goal-ref)/limits[0,:5],-.8,.8),0.]
                np.testing.assert_allclose(point['actions'][t],u,atol=1.e-10,rtol=0.)
        if following:
            pre = point['windows'][k+1]['pre']
            assert [r[1] for r in log[-len(pre):]]==[r['x'] for r in pre]
        lead = 0 if trigger is None else end-trigger
        records.append(dict(start=start,end=end,trigger=trigger,lead=lead,following=following,
                            early=bool(lead and (not following or lead>12))))
    return records


def compare(a,b):
    pair = old.audit.compare(a,b)
    x,y = [old.audit.live_score.first(g) for g in (a,b)]
    assert pair['before']==pair['after']
    assert a['impulse']['choices'][0]==b['impulse']['choices'][0]
    cue = next((r[0] for r in y['windows'][0].get('anticipation',[]) if r[-1]),None)
    change = next((i for i,(u,v) in enumerate(zip(x['actions'],y['actions'])) if u!=v),None)
    assert change is None or change>=cue
    pair.update(cue=cue,change=change,net=0,depth=None)
    if not pair['before']:
        assert not a['returns'] and not b['returns']
        return pair
    assert a['impulse']['choices'][1]==b['impulse']['choices'][1]
    first,second = x['windows'][1],y['windows'][1]
    s,t = [p['placements']['delivered'][1] for p in (x,y)]
    assert s['far_contact']==t['far_contact']
    delta = precision.compare([t['near_bounce']],[s['near_bounce']])
    wins = [p['credit'][1]['legal'] for p in (x,y)]
    return dict(pair,depth=-s['near_bounce']['ball'][1],wins=wins,net=int(wins[1])-int(wins[0]),
                clock=second['t']-first['t'],same_camera=first['ticks'][0]['x']==second['ticks'][0]['x'],
                hits=[bool(z.get('near_contact')) for z in (s,t)],peak=max(delta.values()))


def assess(panels,paired):
    a,b = [panels[k] for k in ROLES]
    positive = sum(x<y for x,y in zip(a['by_twist'],b['by_twist'],strict=True))
    gained,lost = [sum(m['net']==sign for m in paired) for sign in (1,-1)]
    deep = sum(m['net']<0 and m['depth']>=1.10 for m in paired)
    r,total = b['replies']
    passed = bool(gained-lost>=2 and b['total']>=a['total']+2 and positive>=2 and deep==0 and
                  b['median']>=a['median'] and b['zeros']<=a['zeros'] and total and r>=.99*total)
    return dict(gained=gained,lost=lost,deep_lost=deep,positive=positive,passed=passed)


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2054_live_policy as F,tt1065_rotary_transfer as body
    limits_file = old.base.deck.live_wing.w.m.cap.DATA
    files = {Path(__file__),body.MODEL,F.BANK,limits_file,old.sensor.entry.DATA}
    files.update(Path(m.__file__) for m in (body,job,trace,trace.cap,trace.replay,old,old.audit,precision))
    with np.load(F.BANK) as f,np.load(limits_file) as g,np.load(old.sensor.entry.DATA) as v:
        bank,limits,shift = dict(f),g['limits'],v['shift']
    games,cues,cpu,commands = [{k:t() for k in ROLES} for t in (list,list,float,int)]
    replay = 0.
    for slot in range(4):
        geometry = []
        for role in ROLES:
            root = job.folder(slot,role)
            with patch.object(old,'job',job):
                data,checks,geo,elapsed = old.group(slot,role,files,body.Arm(),shift,F,bank,limits)
            geometry.append(geo)
            games[role].extend(data)
            cpu[role] += elapsed
            commands[role] += sum(r['commands'] for r in checks)
            proof = root.parent/'prepared.json'
            meta = _read(proof)
            path = proof.with_suffix('.npz')
            assert meta['source']==digest(root/'fixed.json') and meta['data']==digest(path)
            assert meta['checker']==digest(trace.replay.__file__)
            replay += meta['cpu']
            files.update([proof,path])
            with np.load(path) as z:
                for i,g in enumerate(data):
                    n = 0
                    for j,p in enumerate(g['points']):
                        cues[role].extend(verify_point(p,z[f'{i}_{j}'],role,F,bank,limits,g['impulse']['choices'][n:]))
                        n += len(p['windows'])
        assert geometry[0]==geometry[1]
    panels = {r:old.audit.summarize(games[r]) for r in ROLES}
    paired = [compare(a,b) for a,b in zip(*games.values(),strict=True)]
    return dict(panels=panels,paired=paired,criteria=assess(panels,paired),cpu=cpu,replay=replay,cues=cues,
                commands=commands,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['criteria'],d['cpu'],d['replay'],d['commands'])
    for k,v in d['panels'].items():
        print(k,{key:w for key,w in v.items() if key not in ('movement','bounce')})
        print([r['lead'] for r in d['cues'][k] if r['following'] or r['early']])
