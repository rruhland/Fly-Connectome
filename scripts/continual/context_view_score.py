"""CL249. Check appearance changes separately from reacquisition."""
from pathlib import Path
from time import process_time
import numpy as np
from . import context_views as capture,context_score as old,blade_shape
from .context_views import ROOT,base,job,digest,_read,_write

NAMES = ('pixels','solid','aspect')


def measurements(tests,files):
    groups = []
    cpu = 0.
    for slot,t in enumerate(tests):
        path = ROOT/f'views-{slot}.npz'
        data = job.native.checked(path,files)
        cpu += _read(path.with_suffix('.json'))['cpu']
        np.testing.assert_array_equal(data['poses'],capture.schedule(t['launch']))
        np.testing.assert_array_equal(data['index'],t['index'])
        rows = []
        for series in (t['mask'],data['mask'][:,0],data['mask'][:,1]):
            values = [blade_shape.features(m) for m in np.unpackbits(series,axis=-1)]
            rows.append([v if v is not None else np.full(3,np.nan) for v in values])
        groups.append(rows)
    return np.array(groups),cpu


def run(model,role,t,launch,read,features):
    player = old.agent.Player(model,role)
    choices,keys,refs = [],[],[]
    for i,(x,area) in enumerate(zip(t,features,strict=True)):
        if np.isfinite(area):
            h,table = player.choose(x,area)
            player.record(h,table,read(i,h))
            if all(player.active is not r for r in refs):
                refs.append(player.active)
            keys.append(next(j for j,r in enumerate(refs) if r is player.active))
        else:
            h = 0
            keys.append(-1)
        choices.append(h)
        if i==len(t)-1 or launch[i]!=launch[i+1]:
            player.finish()
    return np.array(choices),np.array(keys)


def series(tests,model,g,areas,items,check=False):
    ids = np.where(tests[0]['group']==g)[0]
    launch = tests[0]['launch'][ids]
    rows = []
    for item in items:
        np.testing.assert_array_equal(item['launch'],launch)
        slots = np.array([base.SHIFTS.index(item['schedule'][b]) for b in item['block']])
        def read(i,h):
            return int(tests[slots[i]]['award'][ids[i],h])
        records = {}
        for k in ('full','forget','cold','wins','faults','plain'):
            a,keys = run(model,k,tests[0]['forecast'][ids],launch,read,areas[slots,ids])
            if check or k=='plain':
                np.testing.assert_array_equal(old.agent.motor.STEPS[a],item['records'][k]['actions'])
            paid = [read(i,h) for i,h in enumerate(a)]
            stable = [bool(tests[s]['outcome'][j,h].all()) for j,s,h in zip(ids,slots,a,strict=True)]
            records[k] = dict(award=paid,stable=stable,actions=old.agent.motor.STEPS[a].tolist(),keys=keys.tolist())
        keys = np.array(records['full']['keys'])
        change = np.diff(slots)!=0
        detect = (np.diff(keys)!=0)&(keys[1:]>=0)&(keys[:-1]>=0)
        rows.append(dict(launch=item['launch'],block=item['block'],records=records,
                         tp=int(sum(change&detect)),fp=int(sum(~change&detect)),n=int(sum(change))))
    result = {k:dict(legal=int(sum(np.count_nonzero(v['records'][k]['award']) for v in rows)),
                     revisit=old.score.comparison(rows,k,2)) for k in rows[0]['records']}
    for k in ('tp','fp','n'):
        result[k] = sum(r[k] for r in rows)
    result['rows'] = rows
    return result


def report():
    start = process_time()
    meta = old.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',meta}
    files.update(Path(o.__file__) for o in (capture,old,old.score,old.agent,old.agent.motor,base,blade_shape,job))
    ref = _read(meta)
    assert all(digest(k)==v for k,v in ref['pins'].items())
    tests,train,_ = base.load(files)
    model = old.agent.motor.Practice(train['forecast'],train['award'])
    f,cpu = measurements(tests,files)
    views = {}
    for i,name in enumerate(('original','tilt','combined')):
        group = {}
        for j,k in enumerate(NAMES):
            group[k] = [{key:series(tests,model,g,f[:,i,:,j],items,i==j==0) for key,items in part.items()}
                        for g,part in enumerate(ref['schedules'])]
        views[name] = group
    def passes(view,k):
        for g,p in enumerate(views[view][k]):
            raw = views[view]['pixels'][g]
            if sum(d['fp'] for d in p.values())>=sum(d['fp'] for d in raw.values()):
                return False
            if any(d['tp']!=d['n'] for d in p.values()):
                return False
            if p['back']['full']['legal']<views['original']['pixels'][g]['back']['full']['legal']-1:
                return False
        return True
    return dict(views=views,passed={v:{k:passes(v,k) for k in NAMES[1:]} for v in ('tilt','combined')},
          missing=int(np.isnan(f[...,0]).sum()),cpu=cpu+process_time()-start,
          pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    result = report()
    _write(ROOT/'results.json',result)
    print({k:v for k,v in result.items() if k not in ('views','pins')})
    for v,group in result['views'].items():
        for k,panels in group.items():
            for p in panels:
                b = p['back']
                print(v,k,sum(r['tp'] for r in p.values()),sum(r['fp'] for r in p.values()),
                    [b[r]['legal'] for r in ('full','forget','cold','wins','faults','plain')],
                    [b[r]['revisit']['legal'] for r in ('full','forget')],p['fixed']['full']['legal'],
                    p['unchanged']['full']['legal'])
