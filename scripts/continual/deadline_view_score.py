"""CL493. Verify all fallback selections and motor outputs under late captures."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from . import deadline_view as job, six_seconds_score as check, rehearsal_stop as guard
from .deadline_view import ROOT, ROLES, study


def report():
    files = {Path(m.__file__) for m in (job,check,check.audit,guard,guard.shadow)}
    cpu = 0.
    rows = []
    stride = study.snapshot.restore().stride
    for slot in range(2):
        row = {}
        for role in (*ROLES,'aligned','assisted','hold'):
            new = role in ROLES
            name = 'online' if role=='aligned' else role
            path = (ROOT if new else study.ROOT)/f'{name}-{slot}.json.gz'
            files.add(path)
            d,score = check.audit.load(path)
            assert d['role']==name
            if not row:
                ref = d
            assert all(d[k]==ref[k] for k in ('condition','release','profile_sha256','case','rig'))
            r = d['record']
            m = check.inspect(d,score,stride)
            m['views'] = dict(Counter(r['views']))
            if new:
                cpu += d['cpu']
                prefix = check.audit.inputs(ref,d)
                m['first_changed'] = prefix if prefix<min(m['ticks'],ref['record']['stats']['ticks']) else None
                step = study.build(role,None,None)
                assert r['views'][0]=='pending'
                paired = job.schedule()
                views = r['views'][1:]
                assert all(paired[i] or v!='both' for i,v in enumerate(views))
                m['late_wrist'] = int((~paired[:len(views)]).sum())
                expiry = guard.Expiry(0)
                m['would_expire'] = None
                for t,((x,q,*_),u) in enumerate(zip(r['history'],r['tape']['actions'],strict=True)):
                    out = step(None if x is None else np.array(x),np.array(q))
                    np.testing.assert_array_equal(out,u[:5])
                    if m['would_expire'] is None and not expiry.check(
                            guard.shadow.clock(t),None if x is None else guard.shadow.clock(t-3)):
                        m['would_expire'] = t
            row[role] = m
            print(slot,role,m['flights'],m['peak'],m['views'],m.get('late_wrist'),m.get('first_changed'),m.get('would_expire'))
        rows.append(row)
    def beats(k):
        return all(r['online']['flights']>r[k]['flights'] for r in rows)
    passed = beats('hold') and all(r['online']['flights']>=r['aligned']['flights']-1 for r in rows)
    out = dict(rows=rows,passed=passed,transfer=beats('cold') and beats('hold'),
               adaptation=beats('frozen'),cpu=cpu,
               pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    print(passed,out['transfer'],out['adaptation'],cpu)
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    report()
