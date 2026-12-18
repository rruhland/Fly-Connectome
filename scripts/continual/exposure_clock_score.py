"""CL516. Reissue forecasts and physical writes for the two internal clocks."""
from pathlib import Path
import json
import numpy as np
from . import scatter_score as compare, exposure_clock as job
from .exposure_clock import diagonal,ROOT
from .scatter_score import check,study,delayed


def step_with_time(role,base,factor):
    args = ('online',base,factor)
    if role=='exposure':
        step = job.transform('online',study.build,base,factor)
    else:
        step = study.build(*args)
    player = step.__self__.player
    reads = []
    adapter = delayed.Deferred(step)
    def act(x,q):
        t = adapter.tick
        u = adapter.step(x,q)
        if player.deadline is not None and not reads:
            assert x is not None and t%2==0
            reads.append((t,player.deadline))
        return u
    return act,reads


def report():
    from . import achieved_drop as base
    files = {Path(__file__)}
    files.update(Path(m.__file__) for m in (compare,job,check,check.audit,base,study,diagonal,delayed))
    stride = study.snapshot.restore().stride
    with np.load(base.optical.DATA) as z:
        factor,_ = base.response.learn(z)
    cpu = 0.
    rows = []
    for i in range(8):
        panel = {}
        for role,root in (('internal',diagonal.ROOT),('exposure',ROOT)):
            path = root/f'online-{i}.json.gz'
            files.add(path)
            data,score = check.audit.load(path)
            assert [data['release'],data['condition']]==json.loads(json.dumps(diagonal.condition(i)))
            if role=='internal':
                ref = data
            else:
                cpu += data['cpu']
            step,reads = step_with_time(role,base,factor)
            stats = compare.grade(data,score,ref,step,stride)
            (tick,deadline), = reads
            at = stats['first_contact_s']
            stats.update(tick=tick,deadline=deadline,
                         error_ms=None if at is None else 1000*(deadline/60-at))
            panel[role] = stats
        a,b = panel.values()
        assert a['tick']==b['tick']==b['divergence']
        np.testing.assert_allclose(a['deadline']-b['deadline'],3.)
        print(i,[(s['flights'],s['error_ms'],s['first_contact_s']) for s in (a,b)])
        rows.append(panel)
    gain = compare.contrast(rows,'exposure','internal')
    good = all(r['exposure']['before_contact'] for r in rows) and min(gain['halves'])>0 and gain['without_best']>0
    print(gain,good,cpu)
    out = dict(rows=rows,contrast=gain,advance=good,cpu=cpu,
        pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
