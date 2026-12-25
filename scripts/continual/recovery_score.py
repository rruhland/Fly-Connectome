"""CL1115. Compare preparation time against the onset of public evidence."""
from pathlib import Path
from time import process_time
import numpy as np
from . import swing_score as common,recovery_trials as job
from .recovery_trials import ROOT,clock,engine,digest,worker,load,source


def summarize(rows):
    old = np.array([r['original']['wins'][0] for r in rows])
    group = np.array([all(r['full']['wins']) for r in rows])&~old
    roles = tuple(rows[0]['times'])
    stats = {}
    def keys(mask):
        return [[r['game'],r['leg']] for r,x in zip(rows,mask) if x]
    for k in roles:
        a = [r['attempts'][k] for r in rows]
        nominal = np.array([x['wins'][0] for x in a])
        stable = np.array([all(x['wins']) for x in a])
        stats[k] = dict(legal=int(nominal.sum()),lost=int((~nominal&old).sum()),
            nominal_saved=int((nominal&~old).sum()),stable=int(stable.sum()),saved=keys(stable&~old),
            retained=int((stable&group).sum()),rejected=sum(x['reason'] is not None for x in a))
    latest = [max((r['times'][k]-r['times']['first'] for k in roles if all(r['attempts'][k]['wins'])),
                  default=None) for r in rows]
    earlier = np.array([t is not None for t in latest]) & group
    before = np.array([any(r['times'][k]<r['times']['first'] and all(r['attempts'][k]['wins'])
                           for k in roles) for r in rows])&group
    first = np.array([all(r['attempts']['first']['wins']) for r in rows])
    return dict(n=len(rows),original=int(old.sum()),full_rescues=int(group.sum()),stats=stats,
        available=keys(earlier),before=keys(before),also_first=keys(before&first),
        latest=[[r['game'],r['leg'],t] for r,t,b in zip(rows,latest,group) if b])


def main():
    start = process_time()
    files = {Path(__file__),Path(common.__file__)}
    limits = engine.motor.Motor(False).limits
    rows,cpu = [],0.
    for slot in range(4):
        d = common.read(slot,ROOT,files)
        cpu += d['cpu']+load(ROOT/f'cuts-{slot}.json',files)['cpu']
        for r,(old,p,s,c,lo,hi) in zip(d['rows'],job.examples(slot,files),strict=True):
            assert (r['game'],r['leg'])==(old['game'],old['leg'])
            assert r['times']==clock.boundaries(p['obs'],lo,hi)
            assert r['error']<1.e-7 and r['original']['wins']==old['scores']['original']['wins']
            for k,i in r['times'].items():
                tape = clock.tape(old['code'],np.array(p['obs'][i][3]),hi-i,limits)
                assert job.prior.prior.study.prior.stamp(tape)==r['attempts'][k]['stamp']
            rows.append(r)
    assert len(rows)==65
    stats = {k:summarize(group) for k,group in dict(all=rows,low=[r for r in rows if r['f'][1]<1.1],
             high=[r for r in rows if r['f'][1]>=1.1],practice=[r for r in rows if r['game']<24],
             later=[r for r in rows if r['game']>=24]).items()}
    assert stats['all']['full_rescues']==24
    for k,d in stats.items():
        print(k,len(d['available']),len(d['before']),len(d['also_first']),
              [(t,s['legal'],s['retained']) for t,s in d['stats'].items()][:4])
    result = dict(stats=stats,cpu=cpu+process_time()-start,max_error=max(r['error'] for r in rows),
                  pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    print(result['cpu'],result['max_error'])
    worker._write(ROOT/'results.json',result)


if __name__=='__main__':
    main()
