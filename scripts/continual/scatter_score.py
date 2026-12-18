"""CL505 and CL508. Verify offsets, control actions and consecutive scores."""
from pathlib import Path
import json
import numpy as np
from . import scatter as job, six_seconds_score as check
from .scatter import study,delayed


def grade(data,score,ref,step,stride):
    r = data['record']
    assert all(ref[k]==data[k] for k in ('profile_sha256','condition','case','rig','release','release_index'))
    t = check.audit.inputs(ref,data)
    same = t==min(len(r['history']),len(ref['record']['history']))
    for (x,q,*_),u in zip(r['history'],r['tape']['actions'],strict=True):
        np.testing.assert_array_equal(step(x,np.asarray(q)),u[:5])
    contacts = [e for e in r['tape']['events'] if e['kind']=='contact']
    if contacts:
        stats = check.inspect(data,score,stride)
    else:
        # The original scorer measures maximum contact drift, undefined on misses.
        with job.patch.object(check.audit,'drift',lambda r:None):
            stats = check.inspect(data,score,stride)
    a = r['tape']['events']
    assert a[0]['kind']=='release'
    np.testing.assert_allclose(np.subtract(a[0]['ball'],[0.,-.994,1.1044]),data['release'][0],atol=1.e-10)
    np.testing.assert_array_equal(a[0]['velocity'],data['release'][1])
    # Ignore the sub-encoder initial setpoint alignment.
    u = np.asarray(r['tape']['actions'])[:,:5]
    motion = next((i for i,row in enumerate(u) if i and np.any(row)),None)
    impact = contacts[0]['time'] if contacts else None
    stats.update(motion=motion,first_contact_s=impact,collider=a[-1].get('collider'),
                 divergence=None if same else t,read=r['stats']['first_read'],
                 before_contact=bool(motion is not None and impact is not None and motion/60<impact),
                 blade_gap=r['proof']['blade_gripper_m'],nearest=r['proof']['nearest'][2])
    return stats


def contrast(rows,a,b):
    deltas = [r[a]['flights']-r[b]['flights'] for r in rows]
    return dict(deltas=deltas,gains=sum(x>0 for x in deltas),losses=sum(x<0 for x in deltas),
                without_best=sum(deltas)-max(deltas),halves=[sum(deltas[:4]),sum(deltas[4:])])


def report(diagonal=False):
    module = job
    if diagonal:
        from . import diagonal as module
    ROOT,ROLES = module.ROOT,module.ROLES
    from . import achieved_drop as base
    files = {Path(m.__file__) for m in (module,job,study,check,check.audit,base,delayed)}
    files.add(Path(__file__))
    stride = study.snapshot.restore().stride
    with np.load(base.optical.DATA) as z:
        factor,_ = base.response.learn(z)
    cpu = 0.
    rows = []
    for i in range(8):
        panel = {}
        for role in ROLES:
            path = ROOT/f'{role}-{i}.json.gz'
            files.add(path)
            d,score = check.audit.load(path)
            assert d['role']==role and d['release_index']==i%4+1
            assert [d['release'],d['condition']]==json.loads(json.dumps(module.condition(i)))
            if role=='online':
                ref = d
            step = delayed.Deferred(study.build(role,base,factor)).step
            panel[role] = grade(d,score,ref,step,stride)
            cpu += d['cpu']
        print(i,[(k,v['flights'],v['divergence'],v['motion'],v['collider']) for k,v in panel.items()])
        rows.append(panel)
    diff = {k:contrast(rows,'online',k) for k in ROLES[1:]}
    paired = diff['hold']
    active = [r['online']['flights'] for r in rows]
    passed = min(active)>0 and sum(n>=3 for n in active)>=6 and min(paired['halves'])>0 and all(
        sum(d>0 for d in paired['deltas'][i:i+4])>=3 for i in (0,4))
    learned = all(min(diff[k]['halves'])>0 and diff[k]['without_best']>0 for k in ('frozen','cold'))
    print(diff,passed,learned,cpu)
    out = dict(rows=rows,contrasts=diff,passed=passed,learned=learned,cpu=cpu,
        pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--diagonal',action='store_true')
    report(cli.parse_args().diagonal)
