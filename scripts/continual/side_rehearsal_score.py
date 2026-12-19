"""CL600. Verify exact sampled outputs and test failure handling in memory."""
from pathlib import Path
from time import process_time
import json
from unittest.mock import patch
from . import side_rehearsal as job, side_transfer as trial
from .side_rehearsal import mount,ROOT,previous
from .mount_guard_score import prior,suite,audit,MS,guard,drop,shadow


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',trial.ROOT/'results.json',drop.source.FIT,drop.source.split.DATA}
    files.update(Path(m.__file__) for m in (job,job.feedback,previous,previous.checked,previous.checked.content,
        trial,previous.learned,mount,prior,suite,audit,guard,drop,drop.source,drop.fit,drop.source.reflex,
        drop.source.split,drop.study,shadow.snapshot,shadow,guard.dated,guard.original,guard.queue,
        guard.queue.start,guard.deferred_read,guard.compact_guard,guard.compact_guard.compact))
    rows = []
    for i in range(4):
        for key,role in [('half','online'),('static','frozen')]:
            path = trial.ROOT/f'{key}-{i}.json.gz'
            files.add(path)
            d,_ = audit.load(path)
            r = d['record']
            angle = d['survey']['visible'][0]
            data,pending = suite.inputs(r)
            assert mount.queue.start.quantized(data)['encoders'][0]['q']==d['survey']['q']
            with patch.object(mount,'motor',job.motor),patch.object(suite,'job',guard),mount.selected(angle,role):
                row = suite.evaluate(r)
                assert row['normal']['moves'] and row['at_write']['stop']==2 and not row['at_write']['moves']
                assert all(x['stop']==x['t'] and x['reason']=='deadline' for x in row['faults'])
                row['repeats'] = [row['measured']]+[guard.check(data,pending,2*MS) for _ in range(4)]
                row.update(case=i,role=role,ticks=len(r['history']))
                rows.append(row)
                print(i,role,row['normal'],[v['reason'] for v in row['repeats']],flush=True)
    result = dict(rows=rows,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
