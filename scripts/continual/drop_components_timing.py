"""CL630. Replay motor deadlines on recorded packets and audit stereo support."""
from pathlib import Path
from unittest.mock import patch
from time import process_time
from . import first_stereo, side_rehearsal_score as timing
from .side_rehearsal_score import mount,job,suite,guard,audit,MS
from .drop_components import ROOT
from .drop_feedback import worker,digest


def early(record,first):
    # Delivery tick t uses the estimate at t-4, recorded by the next external capture.
    views = record['views']
    return first_stereo.screen({t:views[(t-2)//2] for t,(x,*_) in enumerate(record['history'])
                                if x is not None},first)


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',ROOT/'results.json',job.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (timing,first_stereo,mount,job,job.feedback,job.previous,
        job.previous.learned,suite,guard,audit,guard.compact_guard,guard.compact_guard.compact,
        guard.dated,guard.original,guard.deferred_read,guard.queue,guard.queue.start))
    rows = []
    for i in range(4):
        for k,role in [('half','online'),('static','frozen')]:
            path = ROOT/f'{k}-{i}.json.gz'
            files.add(path)
            d,_ = audit.load(path)
            r = d['record']
            data,pending = suite.inputs(r)
            angle = d['survey']['visible'][0]
            assert mount.queue.start.quantized(data)['encoders'][0]['q']==d['survey']['q']
            with patch.object(mount,'motor',job.motor),patch.object(suite,'job',guard),mount.selected(angle,role):
                row = suite.evaluate(r)
                assert row['normal']['moves'] and row['at_write']['stop']==2 and not row['at_write']['moves']
                assert all(x['stop']==x['t'] and x['reason']=='deadline' for x in row['faults'])
                row['repeats'] = [row['measured']]+[guard.check(data,pending,2*MS) for _ in range(4)]
                row.update(case=i,role=role,ticks=len(r['history']),early=early(r,row['normal']['first']))
                rows.append(row)
                print(i,role,row['early'],[v['reason'] for v in row['repeats']],flush=True)
    worker._write(ROOT/'timing.json',dict(rows=rows,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
