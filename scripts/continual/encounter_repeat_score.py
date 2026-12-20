"""CL694. Score two panels and distinguish policy timing from measured movement."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json
import sys
from . import encounter_repeat as job,second_encounter_score as earlier
from .encounter_repeat import ROOT,ROLES,trial
from .second_encounter import evidence,digest,worker,audit,proof


def compare(d):
    test = evidence.compare
    scores = d['scores']
    return {k+'_'+b:test(scores,k,b) for k,b in (
        ('reset','frozen'),('reset','cold'),('carry','reset'),('swap','reset'),('carry','swap'))}


def differences(left,right):
    a,b = [d['record'] for d in (left,right)]
    first = next((i for i,(x,y) in enumerate(zip(a['history'],b['history'])) if x[1]!=y[1]),None)
    command = audit.grader.verify.contrast(left,right)['action']
    contact = min(next(e['time'] for e in r['tape']['events'] if e['kind']=='contact') for r in (a,b))
    assert first is None or (command is not None and command<first)
    return dict(action=command,encoder=first,contact=60*contact,
                precommand=command is not None and command<60*contact,
                premotion=first is not None and first<60*contact)


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(earlier.__file__),Path(audit.clock.__file__),Path(audit.margin.__file__),
             trial.ROOT/'results.json'}
    past = trial.ROOT
    initial = worker._read(past/'results.json')
    assert all(digest(f)==v for f,v in initial['pins'].items())
    rows,cpu = [],0.
    with job.context():
        table,banks = trial.warm(files)
        for i in range(4):
            sources = trial.memories(table,banks,i)
            row = {}
            for k in ROLES:
                with patch.object(audit,'ROOT',ROOT),patch.object(audit.job,'build',trial.build),patch.object(
                        audit.check,'inspect',proof.inspect):
                    _,v,d = audit.replay(i,k,sources[k],files)
                tag,angle,settings = job.condition(i)
                assert (d['rig'],d['twist'],d['role'])==(tag,angle,k)
                assert [d['release'],d['condition']]==json.loads(json.dumps(settings))
                assert (str(trial.old.right.SCREEN) in d['pins'])==bool(i%2)
                if k=='reset':
                    ref = d
                assert all(ref[f]==d[f] for f in ('survey','profile_sha256','case','release_index'))
                audit.check.audit.inputs(ref,d)
                v.update(vs_reset=audit.grader.verify.contrast(d,ref))
                row[k] = v
                cpu += d['cpu']
            rows.append(row)
    scores = {k:[r[k]['flights'] for r in rows] for k in ROLES}
    tests = [compare(initial),compare(dict(scores=scores))]
    timing = []
    for root in (past,ROOT):
        records = []
        for i in range(4):
            paths = [root/f'{k}-{i}.json.gz' for k in ('reset','frozen')]
            files.update(paths)
            records.append(differences(*map(worker._read,paths)))
        timing.append(records)
    flags = {k:all(t[k]['passed'] for t in tests) for k in tests[0]}
    print({k:(sum(v),v) for k,v in scores.items()},flags)
    worker._write(ROOT/'results.json',dict(rows=rows,scores=scores,comparisons=tests,timing=timing,flags=flags,
        cpu=cpu+process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
