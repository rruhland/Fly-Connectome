"""CL1110. Compare tracking on complete traces and count native opportunities."""
from pathlib import Path
from time import process_time
import numpy as np
from .repetition_trials import ROOT,worker,digest,job,load,teacher,engine
from . import swing_score as common


def summarize(rows):
    def report(attempts):
        return {k:dict(games=sorted(r['game'] for r,s in zip(rows,attempts) if any(s[k])),
                       trials=sum(sum(s[k]) for s in attempts)) for k in ('hit','legal','stable')}
    stats = dict(anchor=report([r['anchor'] for r in rows]))
    errors = []
    for r in rows:
        a,b = (r['scores'][k] for k in ('learn','rotate'))
        assert a[0]==b[0]
        for series in zip(*(s['errors'] for s in a+b[1:]),strict=True):
            if None not in series:
                errors.append(np.linalg.norm(series,axis=1))
    stats.update(matched=len(errors),median=np.median(errors,axis=0).tolist())
    for role in ('learn','rotate'):
        trials = [r['scores'][role] for r in rows]
        per = [report([t[i] for t in trials]) for i in range(3)]
        found = sorted({i for d in per for i in d['stable']['games']})
        stats[role] = dict(attempts=per,found=found)
    n = len(stats['learn']['found'])
    stats['passed'] = n>=max(6,len(stats['rotate']['found'])+2,
                             len(stats['learn']['attempts'][0]['stable']['games'])+2)
    return stats


def main():
    start = process_time()
    files = {Path(__file__),Path(common.__file__)}
    cpu,rows = 0.,[]
    limits = engine.motor.Motor(False).limits
    for slot in range(4):
        d = common.read(slot,ROOT,files)
        cpu += d['cpu']
        earlier = {r['game']:r for r in load(job.ROOT/f'case-{slot}.json.gz',files)['rows']}
        for r in d['rows']:
            old = earlier[r['game']]
            assert old['f'][1]<1.1 and (old['id'],old['leg'])==(r['id'],r['leg'])
            for group in r['scores'].values():
                for attempt in group:
                    batch = teacher.tapes(np.array(attempt['code']),old['lead'],np.array(old['ref']),limits)
                    assert batch.shape[0]==32 and job.prior.stamp(batch)==attempt['stamp']
                    assert np.all(np.array(attempt['stable'])<=attempt['legal'])
            rows.append(r)
    assert len(rows)==len({r['game'] for r in rows})==12
    stats = summarize(rows)
    result = dict(stats=stats,cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    worker._write(ROOT/'results.json',result)
    print(stats['matched'],stats['median'],stats['learn']['found'],stats['rotate']['found'],result['cpu'])


if __name__=='__main__':
    main()
