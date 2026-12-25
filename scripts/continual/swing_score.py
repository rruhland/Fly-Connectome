"""CL1107. Check each correction and distinguish improvements in sent and measured motion."""
from pathlib import Path
from time import process_time
import numpy as np
from . import swing_trials as run
from .swing_trials import study,source,fit,memory,prior,old,ROLES,ROOT,worker,digest,engine


def summarize(rows,roles):
    scores = np.array([x['wins'] for x in rows])
    touched = np.array([x['contact'] for x in rows])
    usual = scores[:,0]
    stable = scores.all(1)
    def count(a,b):
        return dict(legal=int(a.sum()),saved=[r['index'] for r,c in zip(rows,a&~b) if c],
                    lost=[r['index'] for r,c in zip(rows,b&~a) if c])
    def ratios(field):
        path = [np.asarray(x[field]) for x in rows]
        u = np.concatenate([p if field=='command' else 60*np.diff(p,axis=1) for p in path],axis=1)
        jerk = np.concatenate([3600*np.diff(p,n=2 if field=='command' else 3,axis=1)
                               *(1 if field=='command' else 60) for p in path],axis=1)
        return np.linalg.norm(jerk.reshape(len(roles),-1),axis=1)/np.linalg.norm(u.reshape(len(roles),-1),axis=1)
    sent,measured = map(ratios,('command','q'))
    return {k:dict(nominal=count(usual[:,j],usual[:,0]),stable=count(stable[:,j],stable[:,0]),
                   touch=int(touched[:,j].sum()),changed=int(sum(np.max(abs(np.subtract(r['command'][0],r['command'][j])))>1.e-9
                       for r in rows)),command=float(sent[j]),measured=float(measured[j]))
            for j,k in enumerate(roles)}


def read(slot,root,files):
    path = root/f'case-{slot}.json.gz'
    files.add(path)
    d = worker._read(path)
    for k,v in d['pins'].items():
        assert digest(k)==v
        files.add(Path(k))
    return d


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    bank,_,_ = prior.training(files)
    limits = engine.motor.Motor(False).limits[:,:5]
    forecasts = study.predictions(files)
    rows,cpu = [],0.
    for slot in range(4):
        d = read(slot,ROOT,files)
        cpu += d['cpu']+worker._read(ROOT/f'cuts-{slot}.json')['cpu']
        for x,(s,p,t,j,r,h) in zip(d['rows'],source.cases(slot,files),strict=True):
            i = int(s['index'][0])
            assert (i,j,x['id'])==(x['game'],x['leg'],p['card']['id'])
            batch,end = study.actions(bank,np.array(h['ref']),limits,r,forecasts.pop((i,j)))
            assert x['stamp']==prior.stamp(batch) and x['end']==end
            np.testing.assert_array_equal(x['command'],batch[:,:x['m']])
            assert x['wins'][0][0]==p['placements']['delivered'][j]['near_landed']
            if j:
                assert np.linalg.norm(np.diff(batch[2],2,axis=0))<=np.linalg.norm(np.diff(batch[1],2,axis=0))+1.e-9
                rows.append(dict(x,index=[i,j]))
            else:
                assert x['wins'][0]==[True]*len(ROLES)
    assert not forecasts and len(rows)==115
    stats = summarize(rows,ROLES)
    checks = {k:stats[k]['nominal']['legal']>stats['original']['nominal']['legal']
              and stats[k]['stable']['legal']>stats['original']['stable']['legal']
              and stats[k]['command']<=stats['original']['command'] for k in ROLES[1:]}
    result = dict(stats=stats,checks=checks,cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    worker._write(ROOT/'results.json',result)
    for k,z in stats.items():
        print(k,z['nominal']['legal'],z['stable']['legal'],z['touch'],z['changed'],z['command'],z['measured'])
    print(result['cpu'])


if __name__=='__main__':
    main()
