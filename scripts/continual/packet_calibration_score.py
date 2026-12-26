"""CL1561. Compare optical error with native consequences of the same revision."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import packet_calibration as cal, signed_response_archive as archive


def summarize(rows):
    wins = np.array([r['wins'] for r in rows])
    stable = wins.all(1)
    prior = wins[:,0,0]
    motion = []
    for r in rows:
        n = min(r['steps'])
        u = np.array(r['rates'])[:,:n-1]
        q = np.array(r['q'])[:,:n]
        changes = abs(np.diff(u,axis=1)).sum((1,2))
        turns = 60*abs(np.diff(q,n=2,axis=1)).sum((1,2))
        motion.append(np.column_stack((changes,turns)))
    mean = np.mean(motion,axis=0)
    error = np.array([abs((np.asarray(r['predictions'])-r['label'])[:,:3]/cal.SCALE[:3]).mean(1)
                      for r in rows if r['label'] is not None])
    first = np.array([r['first'] for r in rows])
    result = {}
    for i,role in enumerate(cal.ROLES):
        result[role] = dict(legal=wins[:,:,i].sum(0).tolist(),stable=int(stable[:,i].sum()),
            contact=sum(r['hit'][i] for r in rows),
            saved=int(sum(~prior&wins[:,0,i])),lost=int(sum(prior&~wins[:,0,i])),
            stable_new=int(sum(~stable[:,0]&stable[:,i])),stable_lost=int(sum(stable[:,0]&~stable[:,i])),
            rescued=int(sum(~prior&stable[:,i])),error=float(error[:,i].mean()),
            first_error=float(error[:5,i].mean()),first_legal=int(sum(first&wins[:,0,i])),
            command=float(mean[i,0]),velocity=float(mean[i,1]))
    return dict(total=len(rows),first=int(first.sum()),supported=sum(r['supported'] for r in rows),
                roles=result)


def main():
    start = process_time()
    source = cal.ROOT/'trials.json.gz'
    data = archive.read(source)
    assert all(archive.digest(k)==v for k,v in data['pins'].items())
    rows = sorted(data['rows'],key=lambda r:(r['panel'],r['game'],r['leg']))
    assert all(r['label'] is not None for r in rows)
    stats = {'all':summarize(rows)}
    for g in sorted({r['panel'] for r in rows}):
        stats[str(g)] = summarize([r for r in rows if r['panel']==g])
    stats['old'] = summarize([r for r in rows if r['panel'] in (488,523,1558)])
    stats['intercept'] = summarize([r for r in rows if r['panel'] in (909,914)])
    compact = [{k:v for k,v in r.items() if k not in ('rates','q')} for r in rows]
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in
            (source,Path(__file__),Path(archive.__file__),Path(cal.__file__))}
    result = dict(stats=stats,rows=compact,pins=pins,native_cpu=data['cpu'],score_cpu=process_time()-start)
    (cal.ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k,r in stats.items():
        print(k,r['total'],[(name,m['legal'][0],m['stable']) for name,m in r['roles'].items()])
    print(result['native_cpu'],result['score_cpu'])


if __name__=='__main__':
    main()
