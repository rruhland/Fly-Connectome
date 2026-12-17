"""CL402. Distinguish observed movement, contact, legal return and clearance."""
from pathlib import Path
import numpy as np
from . import reach_window_verify as proof
from .reach_window_verify import ROOT,teacher,source,digest,_read,_write


def grade(r):
    n = len(r['targets'])
    assert n==24
    meta = r['meta']
    assert r['hit'][0]==meta['contact'] and r['award'][0][0]==meta['legal']
    stages = {}
    for i,k in enumerate(teacher.ROLES):
        start = 1+n*i
        all_ids = list(range(start,start+n))
        ids = [j for j in all_ids if r['same'][j] and not r['blocked'][j]]
        errors = [r['errors'][j-1] for j in ids if r['errors'][j-1] is not None]
        stages[k] = dict(valid=len(ids),changed=sum(not r['same'][j] for j in all_ids),
             blocked=sum(bool(r['blocked'][j]) for j in all_ids),hits=sum(r['hit'][j] for j in ids),
             legal=sum(r['award'][j][0] for j in ids),stable=sum(all(r['award'][j]) for j in ids),
             min_error=min(errors,default=None))
    return dict(meta,stages=stages)


def decision(rows):
    def metric(k):
        lost = [r for r in rows if not r['legal']]
        def rescued(field):
            return [r['id'] for r in lost if r['stages'][k][field]]
        low = [r['id'] for r in lost if r['leg']==1 and r['stages'][k]['stable']]
        return dict(hits=rescued('hits'),legal=rescued('legal'),stable=rescued('stable'),shared=low,
            passed=len(low)>=2 or len(rescued('stable'))>=4)
    return {k:metric(k) for k in teacher.ROLES}


def report():
    files = {Path(__file__),Path(proof.__file__),Path(teacher.__file__),proof.job.job.motor.BANK}
    limits = proof.job.job.motor.Motor(False).limits[:,:5]
    totals = dict(capture=0.,trial=0.,replay=0.)
    rows = []
    branches = 0
    for slot in range(4):
        def load(k,file):
            p = ROOT/file
            files.add(p)
            d = _read(p)
            assert all(digest(path)==v for path,v in d['pins'].items())
            totals[k] += d['cpu']
            return d
        load('capture',f'cuts-{slot}.json')
        cases = load('trial',f'case-{slot}.json.gz')
        checks = iter(load('replay',f'verify-{slot}.json.gz')['rows'])
        for row,(_,p,_,_,meta,h) in zip(cases['rows'],source.cases(slot,files),strict=True):
            assert meta==row['meta']
            expected = teacher.courses(row['targets'],meta,p,limits)
            commands = np.array(row['commands'])[row['index']]
            np.testing.assert_array_equal(expected,commands)
            assert abs(commands).max()<=.8
            v = grade(row)
            branches += row['branches']
            index = proof.select(row)
            v['verified'] = None
            if index is not None:
                z = next(checks)
                assert z['index']==index and z['id']==meta['id']
                e = z['evidence']
                assert teacher.phase.clean(e)==z['clean']
                length = min(teacher.HORIZON,len(e['actions']))
                np.testing.assert_array_equal(commands[index,:length],np.asarray(e['actions'])[:length,:5])
                v['verified'] = dict(role=z['role'],same=e['same'],legal=bool(e['paid']),
                                      violations=len(e['blocked']),clean=z['clean'])
            rows.append(v)
        assert next(checks,None) is None
    assert len(rows)==9 and sum(r['legal'] for r in rows)==1
    return dict(rows=rows,decision=decision(rows),branches=branches,cpu=totals,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for r in d['rows']:
        print(r['id'],r['cue'],r['cue']-r['first'],
              [(s['hits'],s['legal'],s['stable'],s['changed'],round(s['min_error'] or 0.,3))
               for s in r['stages'].values()],r['verified'])
    print(d['decision'],d['branches'],d['cpu'])
