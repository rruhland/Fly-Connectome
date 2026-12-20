"""CL692. Verify matched starts and later public commands on a second drop."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json
import sys
from . import second_encounter as job
from .second_encounter import ROOT,ROLES,old,audit,proof,evidence,digest,worker


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(audit.clock.__file__),Path(audit.margin.__file__)}
    table,banks = job.warm(files)
    rows,cpu = [],0.
    for i in range(4):
        sources = job.memories(table,banks,i)
        row = {}
        for k in ROLES:
            with patch.object(audit,'ROOT',ROOT),patch.object(audit.job,'build',job.build),patch.object(
                    audit.check,'inspect',proof.inspect):
                _,v,d = audit.replay(i,k,sources[k],files)
            tag,angle,settings = job.condition(i)
            assert (d['rig'],d['twist'],d['role'])==(tag,angle,k)
            assert [d['release'],d['condition']]==json.loads(json.dumps(settings))
            assert (str(old.right.SCREEN) in d['pins'])==bool(i%2)
            if k=='reset':
                ref = d
            assert all(ref[f]==d[f] for f in ('survey','profile_sha256','case','release_index'))
            audit.check.audit.inputs(ref,d)
            v.update(vs_reset=audit.grader.verify.contrast(d,ref))
            row[k] = v
            cpu += d['cpu']
        rows.append(row)
    scores = {k:[r[k]['flights'] for r in rows] for k in ROLES}
    results = {k:{b:evidence.compare(scores,k,b) for b in ('reset','swap','frozen','cold')}
               for k in ('carry','motor','precision')}
    passed = all(results['carry'][k]['passed'] for k in ('reset','swap','frozen'))
    print({k:(sum(v),v) for k,v in scores.items()},passed)
    worker._write(ROOT/'results.json',dict(rows=rows,scores=scores,comparisons=results,passed=passed,
        cpu=cpu+process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
