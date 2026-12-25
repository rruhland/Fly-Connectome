"""CL1116. Learn when a recovery can safely preserve competing movements."""
from pathlib import Path
from time import process_time
import numpy as np
from . import recovery_trials as job
from .recovery_trials import states,clock,load,engine,worker,digest

ROOT = Path('artifacts/cl1116_time_corridor')


def examples(files,limits):
    rows = []
    for slot in range(4):
        d = load(job.ROOT/f'case-{slot}.json.gz',files)
        old = load(job.prior.ROOT/f'case-{slot}.json.gz',files)
        proposed = {(r['id'],r['leg']):r for r in old['rows']}
        extra = {(r['id'],r['leg']) for r in d['rows'] if not r['original']['wins'][0]
                 and all(r['attempts']['recovery']['wins'])}
        base = {(r['id'],r['leg']):r for r in load(states.ROOT/f'case-{slot}.json.gz',files)['rows']}
        for game,p,requests in states.points(slot,files):
            obs = p['obs']
            for (_,prev),(j,r) in zip(requests.values(),list(requests.values())[1:]):
                key = p['card']['id'],j
                b = base[key]
                rescue = key in extra
                if not rescue and not b['wins'][0][0]:
                    continue
                start,end = prev['recovery']+4,r['tick']
                times = clock.boundaries(obs,start,end)
                first = times['first']
                home = np.array(obs[first][3][:5])
                if rescue:
                    code = proposed[key]['code']
                    initial = np.array(obs[start][3][:5])
                    u = clock.tape(code,initial,end-start,limits)
                    stop = end+round(code[10])-5
                    goal = initial
                    for step in u[:stop-start]:
                        goal = np.clip(goal+limits[0]*step,*limits[1:])
                else:
                    stop = end+round(60*b['f'][2]+b['code'][10])-5
                    goal = np.array(obs[stop][3][:5])
                assert stop>=end and b['game']==game
                rows.append(dict(game=game,leg=j,at=first-times['credit'],room=stop-first,
                    goal=goal.tolist(),home=home.tolist(),rescue=rescue))
    return sorted(rows,key=lambda r:(r['game'],r['leg']))


def intervals(rows,speed,limits):
    home = np.array(rows[0]['home'])
    result = []
    for r in rows:
        np.testing.assert_allclose(r['home'],home,atol=1.e-7,rtol=0.)
        delta = speed*r['room']
        lo,hi = np.maximum(limits[1],r['goal']-delta),np.minimum(limits[2],r['goal']+delta)
        if not r['rescue']:
            lo,hi = np.minimum(lo,home),np.maximum(hi,home)
        result.append((lo,hi))
    return np.array(result)


def conflicts(boxes,times,speed):
    # Each coordinate is a Lipschitz extension of intervals on a line.
    # Pairwise compatibility suffices. See also the explicit path below.
    extra = boxes[:,None,0]-boxes[None,:,1]-abs(times[:,None]-times[None,:])[:,:,None]*speed
    return np.maximum(extra,extra.transpose(1,0,2))>1.e-8


def subset(bad,protect,options):
    # Binary branch on conflicting rescue examples. Earlier examples win ties.
    allowed = [i for i in options if not bad[i,protect].any()]
    best = []
    def search(taken,pending):
        nonlocal best
        if len(taken)>len(best):
            best = taken
        while len(taken)+len(pending)>len(best):
            i,*pending = pending
            search(taken+[i],[j for j in pending if not bad[i,j]])
    search([],allowed)
    return best


def path(boxes,times,speed,home,queries):
    room = abs(queries[:,None]-times[None,:])[:,:,None]*speed
    lo = (boxes[None,:,0,:]-room).max(1)
    hi = (boxes[None,:,1,:]+room).min(1)
    assert np.all(lo<=hi+1.e-8)
    return np.clip(home,lo,hi)


def evaluate(rows,limits,speed,constant=False):
    boxes = intervals(rows,speed,limits)
    times = np.array([0 if constant else r['at'] for r in rows])
    rescue = np.array([r['rescue'] for r in rows])
    train = np.array([r['game']<24 for r in rows])
    home = np.array(rows[0]['home'])
    axis = conflicts(boxes,times,speed)
    bad = axis.any(-1)
    def ids(mask):
        return np.flatnonzero(mask).tolist()
    def fit(population,teachers):
        protect = ids(population&~rescue)
        selected = subset(bad,protect,ids(teachers&rescue))
        return protect+selected,selected
    def score(selection):
        return np.all((selection>=boxes[:,0]-1.e-8)&(selection<=boxes[:,1]+1.e-8),axis=1)
    def report(y,mask):
        return dict(reached=ids(y&mask&rescue),lost=ids(~y&mask&~rescue))
    used,practiced = fit(train,train)
    course = path(boxes[used],times[used],speed,home,np.arange(times.max()+1))
    assert np.all(abs(np.diff(course,axis=0))<=speed+1.e-8)
    fixed = course[times]
    ok = score(fixed)
    assert ok[used].all()
    online = fixed.copy()
    for i in ids(~train):
        active,_ = fit(train|(np.arange(len(rows))<i),train)
        online[i] = path(boxes[active],times[active],speed,home,times[i:i+1])[0]
    trained = report(ok,train)
    assert trained['reached']==practiced and not trained['lost']
    held = ~train
    win_ids = ids(held&~rescue)
    failed = ids(held&rescue)
    pairs = axis[failed][:,win_ids]
    return dict(practice=trained,fixed=report(ok,held),protect=report(score(online),held),
                neutral=report(score(home),held),oracle=fit(held,held)[1],trajectory=course.tolist(),
                conflict_axes=pairs.any(1).sum(0).tolist(),incompatible=pairs.any(2).sum(1).tolist(),
                choices=failed,protected=win_ids)


def main():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),engine.motor.BANK}
    files.update(Path(m.__file__) for m in (job,states,clock,clock.teacher,clock.teacher.pace,engine,engine.motor))
    limits = engine.motor.Motor(False).limits[:,:5]
    cap = np.array(load(job.prior.prior.ROOT/'results.json',files)['cap'])
    rows = examples(files,limits)
    assert sum(not r['rescue'] for r in rows)==224
    stats = {}
    for name,speed in (('command',.8*limits[0]),('measured',cap)):
        stats[name] = {}
        for k in ('stationary','clock'):
            d = evaluate(rows,limits,speed,k=='stationary')
            stats[name][k] = d
            print(name,k,[(len(d[j]['reached']),len(d[j]['lost'])) for j in ('practice','neutral','fixed','protect')],
                  len(d['oracle']),d['conflict_axes'],d['incompatible'])
    worker._write(ROOT/'results.json',dict(rows=rows,stats=stats,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    main()
