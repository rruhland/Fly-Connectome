"""CL1605. Check paired interventions, selected movements and realized geometry."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import drive_swap_score as previous,rim_target as model
from .rim_target import ROOT,ROLES,ELIGIBLE
from .drive_swap_score import archive


def compact(r,arm,shift):
    record = previous.compact(r)
    full = r['radius']>.055
    assert len(r['codes'])==(len(ROLES) if full else 1)
    if not full:
        record['wins'] = [x*len(ROLES) for x in r['wins']]
        for key in ('hit','first','command','joint','travel','turns','gap'):
            record[key] *= len(ROLES)
        return dict(record,f=r['f'],wide=False,radius=r['radius'])
    f,ref,codes,q = map(np.asarray,(r['f'],r['ref'],r['codes'],r['q']))
    planned,measured = [],[]
    for i,c in enumerate(codes):
        t = max(7.,60*f[2]+c[10])
        j = int(t)
        if j+1>=r['steps'][i]:
            measured.append(None)
            planned.append(float(1000.*np.linalg.norm(model.geometry(arm,shift,ref+c[:5],f,c[10])[0])))
            continue
        actual = q[i,j]+(t-j)*(q[i,j+1]-q[i,j])
        for pose,group in ((actual,measured),(ref+c[:5],planned)):
            g = model.geometry(arm,shift,pose,f,c[10])
            group.append(float(1000.*np.linalg.norm(g[0])))
    assert np.isclose(planned[0],r['radius']*1000.)
    return dict(record,f=r['f'],wide=True,radius=r['radius'],planned=planned,measured=measured)


def support(rows):
    w = np.array([r['wins'] for r in rows])[:,:,:ELIGIBLE]
    old = w[:,0,0]
    return dict(saved=int(sum(~old&w[:,0].any(1))),stable=int(sum(~old&w.all(1).any(1))))


def passed(rows):
    s = support(rows)
    return s['saved']>=2 and s['stable']>=1


def choose(train,test,count=ELIGIBLE):
    a = [r for r in train if r['wide']]
    x = np.array([r['f'] for r in a])
    y = np.array([r['wins'][0][:count] for r in a],float)
    z = np.roll(y,len(y)//2,axis=0)
    observed = np.arange(len(y))[:,None]%count==np.arange(count)
    result = dict(original=[],paired=[],fixed=[],rotated=[],one_arm=[])
    for r in test:
        w = np.exp(-.5*np.sum(((x-r['f'])/model.motor.SCALE)**2,axis=1))
        def paired(labels):
            return int((w@(labels-labels[:,:1])/(1.+w.sum())).argmax())
        single = (.5+w@(observed*y))/(1.+w@observed)
        options = (0,paired(y),int(y.sum(0).argmax()),paired(z),int(single.argmax()))
        for k,i in zip(result,options,strict=True):
            result[k].append(i if r['wide'] else 0)
    return result


def grades(w,h):
    base = w[:,0,0]
    safe = w[:,:,0].all(1)
    old_hit = h[:,0]
    stats = []
    for i in range(w.shape[2]):
        nom,stable = w[:,0,i],w[:,:,i].all(1)
        stats.append(dict(legal=w[:,:,i].sum(0).tolist(),hit=int(sum(h[:,i])),
            saved=int(sum(nom&~base)),lost=int(sum(~nom&base)),stable=int(sum(stable)),
            stable_new=int(sum(stable&~safe)),stable_lost=int(sum(~stable&safe)),
            stable_saved=int(sum(stable&~base)),reached=int(sum(~old_hit&h[:,i])),
            miss_saved=int(sum(nom&~old_hit))))
    return stats


def uptake(train,test):
    choices = choose(train,test)
    report = {}
    for k,arms in choices.items():
        w = np.array([np.array(r['wins'])[:,[0,i]] for r,i in zip(test,arms,strict=True)])
        h = np.array([[r['hit'][0],r['hit'][i]] for r,i in zip(test,arms,strict=True)])
        report[k] = dict(arms=arms,n=sum(i!=0 for i in arms),**grades(w,h)[1])
    return report


def summarize(rows):
    w = np.array([r['wins'] for r in rows])
    h = np.array([r['hit'] for r in rows])
    wide = [r for r in rows if r['wide']]
    measures = np.array([r['ms'] for r in wide])
    roles = dict(zip(ROLES,grades(w,h),strict=True))
    for i,role in enumerate(ROLES):
        for name in ('command','joint','turns','travel','gap','measured','planned'):
            sample = [r[name][i] for r in wide if name!='measured' or None not in r['measured']]
            value = np.median(sample) if name in ('gap','measured','planned') else np.mean(sample)
            roles[role][name] = float(value)
        roles[role]['changed'] = sum(r['first'][i] is not None for r in wide)
    return dict(n=len(rows),measured=sum(None not in r['measured'] for r in wide),roles=roles,wide=len(wide),wide_legal=sum(r['wins'][0][0] for r in wide),
        wide_stable=sum(all(z[0] for z in r['wins']) for r in wide),
        support=support(rows),any_saved=int(sum(~w[:,0,0]&w[:,0].any(1))),
        miss_saved=int(sum(~h[:,0]&w[:,0].any(1))),any_reached=int(sum(~h[:,0]&h.any(1))),
        wide_ms=np.percentile(measures,[50,99,100]).tolist(),late=int(sum(measures>1000/60)))


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import braking_credit as job
    start = process_time()
    trial = ROOT/'trials.json.gz'
    data = archive.read(trial)
    assert all(archive.digest(k)==v for k,v in data['pins'].items())
    assert tuple(data['roles'])==ROLES
    arm,shift = body.Arm(),job.engine.load_shift()
    rows = [compact(r,arm,shift) for r in data['rows']]
    groups = {str(k):[r for r in rows if r['panel']==k] for k in (909,914,1102)}
    assert list(map(len,groups.values()))==[141,101,109]
    train = groups['909']
    if not passed(train):
        train = train+groups['914']
    test = rows[len(train):]
    assert {r['id'] for r in train}.isdisjoint(r['id'] for r in test)
    report = uptake(train,test) if passed(train) else None
    stats = {k:summarize(v) for k,v in dict(groups,all=rows).items()}
    files = [trial,Path(__file__),Path(previous.__file__),Path(model.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    output = dict(rows=rows,stats=stats,practice=len(train),support=support(train),report=report,
                  pins=pins,cpu=process_time()-start)
    with (ROOT/'results.json').open('x') as out:
        json.dump(output,out,separators=(',',':'),allow_nan=False)
    print(stats['all'],output['support'],output['cpu'])


if __name__=='__main__':
    run()
