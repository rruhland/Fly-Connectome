"""CL1108. Conditional savings and changes in execution before contact."""
from pathlib import Path
from time import process_time
import numpy as np

from . import lag_trials as run,swing_score as common
from .lag_trials import ROOT,ROLES,worker,digest,prior,engine,states


def check(rows):
    def saves(start):
        return [r['index'] for r in rows if not r['wins'][0][0] and any(
            all(w[j] for w in r['wins']) for j in (start,start+1))]
    lag,rotated = saves(1),saves(3)
    vel = []
    for r in rows:
        t = r['end']
        if r['m']<=t:
            continue
        q = np.array(r['q'])
        v = 60*(q[:,t]-q[:,t-1])
        vel.append(np.linalg.norm(v-v[0],axis=1))
    return dict(n=len(rows),stats=common.summarize(rows,ROLES),lag=lag,rotated=rotated,
                velocity_n=len(vel),median_velocity_change=np.median(vel,axis=0).tolist() if vel else None,
                passed=len(lag)>=4 and len(lag)>len(rotated))


def main():
    start = process_time()
    files = {Path(__file__),Path(common.__file__)}
    bank,_,_ = prior.training(files)
    bounds = engine.motor.Motor(False).limits[:,:5]
    records,cpu = [],0.
    for slot in range(4):
        d = common.read(slot,ROOT,files)
        cpu += d['cpu']
        data = iter(d['rows'])
        flags = run.load(run.flags.ROOT/f'case-{slot}.json.gz',files)['rows']
        for flag,case in zip(flags,states.cases(slot,files),strict=True):
            if 'wins' not in flag:
                continue
            r = next(data)
            assert r['index']==[flag['game'],flag['leg']]
            batch,end = run.batch_for(*case,bank,bounds)
            assert prior.stamp(batch)==r['stamp'] and end==r['end']
            np.testing.assert_array_equal(batch[:,:r['m']],r['command'])
            records.append(r)
        assert next(data,None) is None
    assert len(records)==66
    panels = [check([r for r in records if r['index'][0]//24==p]) for p in (0,1)]
    for x in panels:
        print(x['n'],len(x['lag']),len(x['rotated']),x['velocity_n'],x['median_velocity_change'])
        print([(k,s['nominal']['legal'],s['stable']['legal'],s['changed']) for k,s in x['stats'].items()])
    d = dict(panels=panels,passed=all(x['passed'] for x in panels),cpu=cpu+process_time()-start,
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    worker._write(ROOT/'results.json',d)
    print(d['cpu'])


if __name__=='__main__':
    main()
