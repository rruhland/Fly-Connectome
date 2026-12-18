"""CL520. Deadlines from actual exposure times under two assumed costs."""
from pathlib import Path
from time import process_time
import json
import numpy as np
from . import guarded_exposure_score as audit, clock_transfer
from .guarded_exposure_score import job,shadow,exposure_clock,transfer_audit

ROOT = Path('artifacts/cl520_expiry_margin')


def prefix(record,delay):
    pending = {}
    for t,(x,*_) in enumerate(record['history']):
        if x is not None:
            stamp = shadow.clock(t-4)
            end = stamp+delay*10**6
            if end<=shadow.clock(t):
                pending[t] = end,stamp,x
    expected = np.array(record['tape']['actions'])[:,:5].copy()
    expected[0] = 0.
    changed = []
    def compare(t,u):
        if not np.array_equal(u,expected[t]):
            changed.append(t)
    result = job.rehearse(audit.control(record),pending,compare)
    return dict(result,changed=len(changed),first_change=min(changed,default=None),ticks=len(expected))


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',audit.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (audit,job,clock_transfer,exposure_clock,transfer_audit))
    rows = []
    for root,slots in ((exposure_clock.ROOT,range(8)),(clock_transfer.ROOT,(0,1,4,5))):
        for slot in slots:
            path = root/f'online-{slot}.json.gz'
            files.add(path)
            record = transfer_audit.load(path)[0]['record']
            result = dict(nominal=prefix(record,60),overload=prefix(record,70))
            rows.append(result)
            print(slot,result['nominal'],result['overload']['stop'])
    ok = all(r['nominal']['writes'] and not r['nominal']['changed'] and
        not r['overload']['writes'] and r['overload']['reason']=='no_track' for r in rows)
    count = sum(r['nominal']['stop'] is None for r in rows)
    out = dict(rows=rows,passed=ok,full=count,cpu=process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(p) for p in files})
    print(ok,count,out['cpu'])
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
