"""CL562. Exact replay and timing fault injection for the surveyed motor."""
from pathlib import Path
from time import process_time
import json
from unittest.mock import patch
from . import mount_guard as job, consumed_guard_score as prior
from .mount_guard import guard,drop,shadow
from .consumed_guard_score import suite,audit,MS

ROOT = Path('artifacts/cl562_mount_guard')


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',drop.ROOT/'results.json',drop.source.FIT,drop.source.split.DATA}
    files.update(Path(m.__file__) for m in (job,prior,suite,audit,guard,drop,drop.source,drop.fit,
        drop.source.reflex,drop.source.split,drop.study,shadow.snapshot,shadow,guard.dated,guard.original,
        guard.queue,guard.queue.start,guard.deferred_read,guard.compact_guard,guard.compact_guard.compact))
    results = []
    for i in range(4):
        for role in ('online','frozen'):
            path = drop.ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,_ = audit.load(path)
            r = d['record']
            angle = d['survey']['visible'][0]
            data,pending = suite.inputs(r)
            assert job.queue.start.quantized(data)['encoders'][0]['q']==d['survey']['q']
            with patch.object(suite,'job',guard),job.selected(angle,role):
                row = suite.evaluate(r)
                assert row['normal']['moves'] and row['at_write']['stop']==2 and not row['at_write']['moves']
                assert all(x['stop']==x['t'] and x['reason']=='deadline' for x in row['faults'])
                row['repeats'] = [row['measured']]+[guard.check(data,pending,2*MS) for _ in range(4)]
                row.update(case=i,role=role,ticks=len(r['history']))
                results.append(row)
                print(i,role,row['normal'],[(x['stop'],x['reason']) for x in row['repeats']],flush=True)
    out = dict(rows=results,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
