"""CL133. Pair only through the first different command and verify native receipts."""
from pathlib import Path
import sys
import numpy as np
from . import live_high as job,opening_score as before,high_trace as trace,central_precision as precision
from .live_high import ROOT,ROLES,_read,_write,digest
from .opening_score import old


def audit(p,z,motor,role,F,bank,limits):
    prepared,decisions = [],[]
    active = 0
    for k,w in enumerate(p['windows']):
        t = w['t']
        tick = {key:np.asarray(v) for key,v in w['ticks'][0].items()}
        np.testing.assert_allclose(z[t,9:19],np.r_[tick['q'][:5],tick['ref'][:5]],atol=1.e-10,rtol=0.)
        f = motor.forecast(tick['x'])
        use = bool(k and f[1]>1.04)
        decisions.append(use)
        if use:
            value = motor.value(f,limits)
            u = job.face.motion(tick['ref'],limits,value[None])[0]
        else:
            u = F.gesture(tick,limits,bank,1)
        n = len(w['ticks'])
        expected = np.zeros((n,6))
        expected[:min(n,32),:5] = u[:n]
        np.testing.assert_allclose(expected,p['actions'][t:t+n],atol=1.e-10,rtol=0.)
        active += n
        log = w.get('anticipation',[])
        if not w.get('outgoing'):
            assert not log
            continue
        end = p['windows'][k+1]['t'] if k+1<len(p['windows']) else len(p['actions'])
        start = w['outgoing'][0][0]
        assert [r[0] for r in log]==list(range(start,end))
        if k+1<len(p['windows']):
            pre = p['windows'][k+1]['pre']
            assert [r[1] for r in log[-len(pre):]]==[r['x'] for r in pre]
        prep = job.Preparation(motor,role)
        lead = 0
        for h,x,ref,flag in log:
            np.testing.assert_allclose(ref,z[h,14:19],atol=1.e-10,rtol=0.)
            cmd = prep.command(x,np.array(ref),limits)
            assert (cmd is not None)==flag
            if flag:
                np.testing.assert_allclose(p['actions'][h],cmd,atol=1.e-10,rtol=0.)
                lead += 1
        prepared.append(lead)
    return decisions,active,prepared


def group(role,files,motor,F,bank,limits):
    from scripts.experimental import tt462_streak_match as match
    games,leads = [],[]
    elapsed = replay = 0.
    active = high = 0
    for slot in range(4):
        folder = job.folder(slot,role)
        plan,meta,geo,choice = [folder/f for f in ('protocol.json','fixed.json','geometry.json','choices.json')]
        proof = folder.parent/'prepared.json'
        data = proof.with_suffix('.npz')
        files.update([plan,meta,geo,choice,proof,data])
        protocol,r,geometry,checks,verification = map(_read,[plan,meta,geo,choice,proof])
        assert geometry==_read(job.stock.folder(slot,'stock')/'geometry.json')
        assert job.protocol(slot,role)==protocol and all(digest(k)==h for k,h in protocol['pins'].items())
        assert r['protocol']==digest(plan) and len(r['files'])==len(checks)==4
        assert verification['source']==digest(meta) and verification['data']==digest(data)
        assert verification['checker']==digest(trace.replay.__file__)
        elapsed += r['cpu']
        replay += verification['cpu']
        with np.load(data) as z:
            for i,h in enumerate(r['files']):
                path = folder/f'fixed-{i:02}.json.gz'
                wrist = folder/f'grip-{i:02}.npz'
                files.update([path,wrist])
                assert digest(path)==h
                g = _read(path)
                assert g['impulse']['grip']==digest(wrist)
                assert g['protocol']==r['protocol'] and g['start']==g['end']==protocol['start'] and g['complete']
                assert match.verify_stream(g,protocol['deck'],i)==r['stats']['scores'][i]
                assert old.audit.live_score.first(g)['card']['id'] not in motor.practiced
                acts = []
                for j,p in enumerate(g['points']):
                    values,n,windup = audit(p,z[f'{i}_{j}'],motor,role,F,bank,limits)
                    acts.extend(values)
                    active += n
                    leads.extend(windup)
                assert acts==checks[i] and g['impulse']['choices']==[0.]*len(acts)
                high += sum(acts)
                games.append(g)
    return games,dict(cpu=elapsed,replay=replay,active=active,high=high,leads=leads)


def first(a,b):
    pair = old.audit.compare(a,b)
    assert pair['before']==pair['after']
    for i,(p,q) in enumerate(zip(a['points'],b['points'])):
        assert (p['card'],p['shot'])==(q['card'],q['shot'])
        t = next((j for j,(u,v) in enumerate(zip(p['actions'],q['actions'])) if u!=v),None)
        if t is None:
            assert p['actions']==q['actions'] and p['credit']==q['credit']
            continue
        for k,(x,y) in enumerate(zip(p['windows'],q['windows'])):
            assert x['t']==y['t']
            if x['t']+len(x['ticks'])<=t and y['t']+len(y['ticks'])<=t:
                assert p['credit'][k]==q['credit'][k]
                continue
            assert k>0
            u,v = [o['placements']['delivered'][k] for o in (p,q)]
            assert u['far_contact']==v['far_contact'] and t>60*u['far_contact']['time']
            delta = precision.compare([u['near_bounce']],[v['near_bounce']])
            k1,k2 = [r['credit'][k]['legal'] for r in (p,q)]
            return dict(pair,point=i,leg=k,change=t,lead=x['t']-t,wins=[k1,k2],net=int(k2)-int(k1),
                        touched=[bool(r.get('near_contact')) for r in (u,v)],peak=max(delta.values()),
                        depth=-u['near_bounce']['ball'][1])
        raise AssertionError('change outside an incoming movement')
    assert len(a['points'])==len(b['points']) and a['returns']==b['returns']
    return dict(pair,change=None,net=0)


def compare(x,y,panels,games):
    paired = [first(a,b) for a,b in zip(games[x],games[y],strict=True)]
    a,b = panels[x],panels[y]
    gains,losses = [sum(v['net']==k for v in paired) for k in (1,-1)]
    deep = sum(v['net']<0 and v['depth']>=1.10 for v in paired)
    needed = 3 if x=='stock' else 2
    passed = gains-losses>=needed and b['total']>=a['total']+needed and b['median']>=a['median']
    if x=='stock':
        passed = passed and deep==0 and b['replies'][0]>=.99*b['replies'][1]
    return dict(gain=gains,loss=losses,deep_lost=deep,passed=passed,records=paired)


def report():
    sys.setrecursionlimit(max(sys.getrecursionlimit(),5000))
    from scripts.experimental import tt2054_live_policy as F,tt1065_rotary_transfer as body
    limit = old.base.deck.live_wing.w.m.cap.DATA
    stock = job.stock.ROOT/'results.json'
    files = {Path(__file__),F.BANK,body.MODEL,limit,old.sensor.entry.DATA,stock}
    files.update(Path(o.__file__) for o in (job,old,old.audit,before,precision,trace,trace.replay))
    motor = job.Motor()
    with np.load(F.BANK) as f,np.load(limit) as l,np.load(old.sensor.entry.DATA) as z:
        bank,limits,shift = dict(f),l['limits'],z['shift']
    games,checks = {},{}
    games['stock'],_,_ = before.game_set('stock',body.Arm(),shift,F,bank,limits,files)
    for role in ROLES:
        games[role],checks[role] = group(role,files,motor,F,bank,limits)
    panels = {k:old.audit.summarize(v) for k,v in games.items()}
    assert panels['stock']['scores']==_read(stock)['panels']['stock']['scores']
    contrasts = {x+'_'+y:compare(x,y,panels,games) for x,y in [('stock','high'),('stock','central'),ROLES]}
    return dict(panels=panels,contrasts=contrasts,checks=checks,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['checks'])
    for k,v in out['panels'].items():
        print(k,{n:r for n,r in v.items() if n not in ('movement','bounce')})
    for k,v in out['contrasts'].items():
        print(k,{n:r for n,r in v.items() if n!='records'})
