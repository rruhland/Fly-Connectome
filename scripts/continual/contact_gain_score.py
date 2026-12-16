"""CL319. Score the public observer against independent native exits."""
from pathlib import Path
from time import process_time
import numpy as np
from . import contact_gain as model,impact_readout as optical
from . import unassisted as rally,reach_reserve as revisit,visible_returns_trials as short,apex_memory_trials as long
from .unassisted import _read,_write,digest

ROOT = Path('artifacts/cl319_contact_gain')


def runs(files):
    with np.load(optical.gap.DATA) as z:
        shift = z['shift']
    for root,start in ((rally.ROOT,2),(revisit.ROOT/'hold',0)):
        group = root.parts[1]
        for slot in range(start,start+2):
            path = root/f'live-{slot}.json.gz'
            files.add(path)
            for g in _read(path)['games']:
                p, = g['points']
                yield group,False,p['card']['id'],[r[1:] for r in p['obs']],shift,0.,p['events']
    for root,role in ((short.ROOT,'steer'),(long.ROOT,'frozen')):
        for slot in range(4):
            path = root/f'case-{slot}.json.gz'
            files.add(path)
            d = _read(path)
            r, = [r for r in d['rows'] if r['role']==role and r['trial']['view']=='wrist']
            yield f'{root.name}-{slot}',True,r['trial']['seed'],r['history'],np.zeros(3),d['offset'],r['trial']['events']


def update(observer,history,arm,shift,offset,wrist):
    q = np.array([r[1][:5] for r in history])
    q[:,4] += offset
    poses = arm.pose(q)
    poses[:,:3] += shift
    last = -1
    for hit in model.detect([r[0] for r in history],poses,.5/60 if wrist else 0.):
        assert last<hit['t']
        last = hit['read']
        v,u,out = hit['incoming'],hit['speed'],hit['outgoing']
        estimates = {k:v+(u-v)*a for k,a in observer.read().items()}
        estimates.update(stationary=-.9*v,optical=out)
        yield dict(**hit,k=observer.count,pred=estimates)
        observer.write(u-v,out-v)


def audit(events,wrist,updates):
    contacts = [e for e in events if e['kind']=='contact' and (wrist or e['side']==1)]
    starts = [e['time']*60 for e in contacts]
    used = set()
    scored = []
    for r in updates:
        if not starts:
            continue
        j = int(np.argmin(abs(np.array(starts)-r['t'])))
        if j in used or abs(starts[j]-r['t'])>2:
            continue
        used.add(j)
        e = contacts[j]
        if wrist:
            truth = next((b['launch_vz'] for b in events if b['kind']=='bounce' and b['index']==e['index']),None)
        else:
            truth = next((b['velocity']@r['n'] for b in events if b.get('collider')=='learner_racket'
                          and b['kind']=='separation' and 0<=b['time']-e['time']<.05),None)
        if truth is None:
            continue
        scored.append(dict(r,n=r['n'].tolist(),truth=truth,dt=r['t']-starts[j],
                           inbound_error=r['incoming']-e['incoming']@r['n']))
    return dict(native=len(starts),matched=len(used),updates=len(updates),scored=scored)


def summarize(trials):
    counts = {k:sum(t[k] for t in trials) for k in ('native','matched','updates')}
    scored = [r for t in trials for r in t['scored']]
    later = [r for r in scored if r['k']]
    mae = {k:float(np.mean([abs(r['pred'][k]-r['truth']) for r in later])) for k in later[0]['pred']}
    passed = (counts['matched']>=max(.70*counts['native'],.90*counts['updates'])
              and mae['bank']<=.90*min(mae['fixed'],mae['first']) and mae['bank']<min(mae['simple'],mae['mean']))
    return dict(**counts,scored=len(scored),later=len(later),mae=mae,passed=passed)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    files = {Path(__file__),body.MODEL,ROOT/'PROTOCOL.md',optical.gap.DATA}
    files.update(Path(m.__file__) for m in (model,optical,body))
    arm = body.Arm()
    observers = {}
    trials = []
    for group,wrist,key,history,shift,offset,events in runs(files):
        state = observers.setdefault(group,model.Observer())
        predictions = list(update(state,history,arm,shift,offset,wrist))
        trials.append(dict(group=group,wrist=wrist,key=key,**audit(events,wrist,predictions)))
    results = {task:summarize([t for t in trials if t['wrist']==(task=='wrist')]) for task in ('table','wrist')}
    return dict(cpu=process_time()-start,results=results,trials=trials,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['results'])
