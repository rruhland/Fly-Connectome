"""CL592. Stop sensory ablations at causal divergence from the recording."""
from pathlib import Path
from time import process_time
import json
import numpy as np
from unittest.mock import patch
from . import axis_rehearsal as job, unmasked_axis as trial
from .axis_rehearsal import mount,ROOT
from .mount_guard_score import prior,suite,audit,MS,guard,drop,shadow


class Diverged(Exception):
    pass


def omission(record,data,pending,omit):
    actions = np.array(record['tape']['actions'])[:,:5].copy()
    actions[0] = 0.
    def verify(t,u):
        if not np.array_equal(u,actions[t]):
            raise Diverged(t,bool(actions[t].any()),bool(u.any()))
    trimmed = {k:v for k,v in pending.items() if k!=omit}
    try:
        out = guard.check(data,trimmed,2*MS,cost=lambda t:(3*MS,2*MS),compare=verify)
    except Diverged as event:
        t,actual,alternative = event.args
        return dict(omit=omit,first=t,change='action',recorded=actual,alternative=alternative)
    return dict(omit=omit,first=out['stop'],change=out['reason'])


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',trial.ROOT/'results.json',drop.source.FIT,drop.source.split.DATA}
    files.update(Path(m.__file__) for m in (job,job.checked,job.checked.content,trial,job.learned,mount,
        prior,suite,audit,guard,drop,drop.source,drop.fit,drop.source.reflex,drop.source.split,
        drop.study,shadow.snapshot,shadow,guard.dated,guard.original,guard.queue,guard.queue.start,
        guard.deferred_read,guard.compact_guard,guard.compact_guard.compact))
    rows = []
    for i in range(4):
        for key,role in [('success','online'),('frozen','frozen')]:
            path = trial.ROOT/f'{key}-{i}.json.gz'
            files.add(path)
            d,_ = audit.load(path)
            record = d['record']
            angle = d['survey']['visible'][0]
            data,pending = suite.inputs(record)
            assert mount.queue.start.quantized(data)['encoders'][0]['q']==d['survey']['q']
            with patch.object(mount,'motor',job.motor),patch.object(suite,'job',guard),mount.selected(angle,role):
                row = suite.evaluate(record)
                assert row['normal']['moves'] and row['at_write']['stop']==2 and not row['at_write']['moves']
                assert all(x['stop']==x['t'] and x['reason']=='deadline' for x in row['faults'])
                row['repeats'] = [row['measured']]+[guard.check(data,pending,2*MS) for _ in range(4)]
                first = row['normal']['first']
                impact = next(e['time'] for e in record['tape']['events'] if e['kind']=='contact')
                missing = [omission(record,data,pending,t) for t in sorted(pending)[:4]]
                assert len(missing)==4
                for m in missing:
                    m['blocked'] = bool(m['change'] not in (None,'action') and m['first']/60<impact)
                    m['delayed'] = bool(m['change']=='action' and m['first']==first and not m['alternative'])
                row.update(case=i,role=role,ticks=len(record['history']),omitted=missing)
                rows.append(row)
                print(i,role,row['normal'],[(r['stop'],r['reason']) for r in row['repeats']],missing,flush=True)
    result = dict(rows=rows,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
