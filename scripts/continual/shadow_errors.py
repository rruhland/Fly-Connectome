"""CL164. Consequences of a single write, evaluated on frozen player receipts."""
from pathlib import Path
from time import process_time
from copy import deepcopy
import sys
import numpy as np
from . import pan_games as play,signed_gap as sensor,gap_forecast_score as review
from .pan_deck import Deck,_read,_write,digest

ROOT = Path('artifacts/cl164_shadow_errors')
ROLES = ('zero','nearest','height','frozen','cold','online','wins','losses','reset')


def records(k,files):
    from scripts.experimental import tt1730_approach_history as opt,tt1065_rotary_transfer as body
    path = Deck(k).root
    meta = path/'results.json'
    stamp = _read(meta)
    assert all(digest(k)==v for k,v in stamp['pins'].items())
    files.update([meta,Path(opt.__file__),Path(body.__file__),body.MODEL,sensor.DATA])
    with np.load(sensor.DATA) as f:
        shift = f['shift']
    arm = body.Arm()
    choices = iter(stamp['checks']['prepared']['decisions'])
    rows = []
    for game in sorted(path.glob('case-*/pan/direct/fixed-*.json.gz')):
        assert digest(game)==stamp['pins'][str(game)]
        for p in _read(game)['points']:
            for leg,w in enumerate(p['windows']):
                r = next(choices)
                assert (r['launch'],r['leg'])==(p['card']['id'],leg)
                if not leg:
                    continue
                prev = p['windows'][leg-1]
                t = p['credit'][leg-1]['t']
                x = next((v for h,v,_,_ in prev['anticipation'] if
                         play.credit_cue.eligible('credit',v,h>t)),None)
                cue = opt.flight(x) if x is not None else None
                est = opt.flight(play.job.early.project(x)) if x is not None else None
                f = opt.flight(w['ticks'][0]['x'])
                gap = sensor.measure(w['ticks'],arm,shift)[[1,3]]
                ordinary = r['prep']==r['stroke']==0
                rows.append(dict(cue=cue,estimate=est,onset=f,action=3*r['prep']+r['stroke'],
                            launch=r['launch'],leg=leg,eligible=ordinary and x is not None and bool(np.isfinite(gap).all()),
                            gap=gap if ordinary else None,won=r['paid']))
    assert next(choices,None) is None
    return rows


def predict(p,r):
    a,b = r['estimate'],r['onset']
    g = p.early.predict(a,None) if a is not None else np.zeros(2)
    h = p.late.predict(b,None)
    first = 0 if a is None else 2 if play.pan.use(a,g) else int(play.arc.active(r['cue']))
    last = 2 if play.pan.use(b,h) else int(play.arc.active(b))
    return 3*first+last,np.array([g,h])


def probe(p,d):
    actions = [predict(p,dict(zip(('cue','estimate','onset'),review.record(d,i)[:3])))[0]
               for i in range(len(d['index']))]
    fixed = d['fixed']
    a = np.asarray(actions)
    early = a//3==2
    late = a%3==2
    assert np.all(early|(a//3==fixed//3)) and np.all(late|(a%3==fixed%3))
    return a,d['paid'][np.arange(len(a)),2*early.astype(int)+late]


def err(pred,target):
    return 1000*np.linalg.norm(pred-target,axis=1)


def run(practice,d,rows,role):
    p = review.train(practice,role)
    start = deepcopy(p)
    before,y0 = probe(p,d)
    effects = {'win':[],'loss':[]}
    errors,changes,write = [],[],[]
    for i,r in enumerate(rows):
        if role=='reset' and i and rows[i-1]['launch']!=r['launch']:
            p = deepcopy(start)
        a,pred = predict(p,r)
        if a!=r['action']:
            changes.append([i,r['launch'],r['leg'],r['action'],a])
        if not r['eligible']:
            continue
        errors.append(err(pred,r['gap']))
        if role not in ('online','cold','wins','losses','reset'):
            continue
        if role=='wins' and not r['won'] or role=='losses' and r['won']:
            continue
        write.append(i)
        follow = next((x for x in rows[i+1:] if x['eligible']),None)
        if role=='reset' and follow is not None and r['launch']!=follow['launch']:
            follow = None
        if follow is not None:
            assert not np.array_equal(follow['onset'],r['onset'])
            prev,old = predict(p,follow)
        p.learn(r['estimate'],r['onset'],None,r['gap'],0)
        if follow is not None:
            curr,new = predict(p,follow)
            difference = err(old,follow['gap'])-err(new,follow['gap'])
            effects['win' if r['won'] else 'loss'].append([*difference,int(prev!=curr)])
    after,y1 = probe(p,d)
    if role=='frozen':
        assert not changes
    e = np.asarray(errors)
    return dict(n=len(errors),mean=e.mean(0).tolist(),first5=e[:5].mean(0).tolist(),
                later=e[5:].mean(0).tolist() if len(e)>5 else None,changes=changes,
                before=int(y0.sum()),retention=review.assess(y1,y0),retention_changes=int((before!=after).sum()),
                effects={k:summary(v) for k,v in effects.items() if v},writes=write)


def summary(rows):
    x = np.asarray(rows)
    return dict(n=len(rows),mean=x[:,:2].mean(0).tolist(),better=(x[:,:2]>0).sum(0).tolist(),
                worse=(x[:,:2]<0).sum(0).tolist(),changed=int(x[:,2].sum()),details=x.tolist())


def report(count):
    sys.setrecursionlimit(5000)
    from . import retained_pan as ret
    start = process_time()
    (practice,d),_,files = review.source.load()
    meta = ROOT/'checks.json'
    assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
    files = set(files)|{Path(__file__),ROOT/'PROTOCOL.md',meta,ret.DATA}
    files.update(Path(x.__file__) for x in (ret,play,sensor,review,review.policy))
    with np.load(ret.DATA) as f:
        np.testing.assert_array_equal(d['index'],f['index'])
        d['paid'] = f['paid']
    groups = []
    for k in range(count):
        rows = records(k,files)
        y = {r:run(practice,d,rows,r) for r in ROLES}
        u = y['online']
        passed = all(np.all(np.array(u['mean'])<y[r]['mean']) for r in ('frozen','cold'))
        passed &= all(s in u['effects'] and min(u['effects'][s]['mean'])>0 for s in ('win','loss'))
        passed &= u['retention']['won']>=u['before']
        groups.append(dict(n=len(rows),roles=y,passed=bool(passed)))
    return dict(groups=groups,passed=all(x['passed'] for x in groups),cpu=process_time()-start,
                retention_cpu=_read(meta)['cpu'],pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report(2 if _read(Deck(0).root/'results.json')['passed'] else 1)
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'],r['retention_cpu'])
    for g in r['groups']:
        for k,v in g['roles'].items():
            print(k,v['n'],np.round(v['mean'],2),len(v['changes']),v['before'],v['retention']['won'])
        for k,v in g['roles']['online']['effects'].items():
            print(k,{a:b for a,b in v.items() if a!='details'})
