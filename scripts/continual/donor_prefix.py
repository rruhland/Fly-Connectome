"""CL691. Compare first divergences only, before the counterfactual becomes stale."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import donor_precision as job
from .donor_precision import ROOT,ARCHIVE,old,worker,digest
from .held_transfer_score import base,audit

verify = audit.grader.verify


def prefix(bank,d,factor,learn,against=None):
    step = old.prior.build(bank,d['survey'],'online',verify.study.build,base,factor)
    p = step.__self__.player
    if not learn:
        p.model.role = 'frozen'
        p.learn = False
    early = verify.job.Earlier(step)
    r = d['record']
    output = []
    for t,(x,q,*_) in enumerate(r['history']):
        angle = np.asarray(q)
        if t and not t%2:
            angle = np.full_like(angle,np.nan)
        u = early.step(x,angle)
        if against is not None and not np.array_equal(u,against[t][:5]):
            return t
        output.append(u)
    if against is None:
        return np.stack(output)
    return None


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(base.__file__),Path(base.response.__file__),audit.source.split.DATA}
    files.update(Path(m.__file__) for m in (verify,verify.study,verify.job,job,job.body))
    banks,_ = job.checkpoints(files)
    with np.load(audit.source.split.DATA) as data:
        factor,_ = base.response.learn(data)
    results = {}
    for s in old.SOURCES:
        for k in old.KINDS:
            key = s+'_'+k
            crossed = job.cross(banks,key)
            for arm,match in [('motor',key),('precision','practice'),('scale','practice')]:
                rows = []
                for i in range(4):
                    path = ARCHIVE/f'{match}-{i}.json.gz'
                    files.add(path)
                    d = worker._read(path)
                    assert all(digest(p)==v for p,v in d['pins'].items())
                    tape = d['record']['tape']
                    t = next(v['time'] for v in tape['events'] if v['kind']=='contact')
                    actual = tape['actions']
                    assert prefix(banks[match],d,factor,True,actual) is None
                    frozen = prefix(banks[match],d,factor,False)
                    assert prefix(crossed[arm],d,factor,False,frozen) is None
                    tick = prefix(crossed[arm],d,factor,True,actual)
                    rows.append(dict(first=tick,contact=t,margin_ms=None if tick is None else 1000*(t-tick/60)))
                passed = all(any(r['margin_ms'] is not None and r['margin_ms']>0 for r in rows[i::2]) for i in (0,1))
                results[key+'_'+arm] = dict(rows=rows,passed=passed)
                print(key,arm,[r['first'] for r in rows],passed,flush=True)
    worker._write(ROOT/'prefix.json',dict(results=results,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
