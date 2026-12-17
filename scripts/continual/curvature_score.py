"""CL421. Verify decoder, reissue every held command and audit prior outcomes."""
from pathlib import Path
import sys
import numpy as np
from . import curvature_trials as trial,motion_span_score as audit
from .curvature_trials import ROOT,job,source,skill,digest,_read,_write
from .curvature_policy import ROLES


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(trial.__file__),Path(audit.__file__)}
    m = job.motor.Motor(False)
    blocks,cost = [],0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        original = source.ROOT/path.name
        files.update((path,original))
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cost += d['cpu']
        samples,policy,bank = trial.load(slot,files,m,body.Arm())
        for r,(i,j,uid,_,h,sign),o in zip(d['rows'],samples,_read(original)['rows'],strict=True):
            assert (i,j,uid)==(r['i'],r['leg'],r['id'])==(o['i'],o['leg'],o['id'])
            actions,_ = trial.test(m,h,sign,policy,bank)
            np.testing.assert_array_equal(actions,r['commands'])
            base = 6+int(sign==1)
            np.testing.assert_array_equal(actions[0],o['commands'][base])
            assert r['outcomes'][0]==o['outcomes'][base]
        blocks.append(d['rows'])
    a,b = blocks[0]+blocks[1],blocks[2]+blocks[3]
    assert (len(a),len(b))==(81,55)
    assert {r['id'] for r in a}.isdisjoint(r['id'] for r in b)
    panels = {k:audit.evaluate(rows,ROLES,{}) for k,rows in [('A',a),('B',b),('total',a+b)]}
    v = panels['total']
    passed = all(p['quadratic']['legal']>p['base']['legal'] for p in panels.values())
    passed &= v['quadratic']['stable']>v['base']['stable']
    passed &= all(v['quadratic']['legal']>v[k]['legal'] for k in ROLES if k!='quadratic')
    return dict(panels=panels,advance=passed,cpu=cost,branches=sum(r['branches'] for r in a+b),
        ms=np.percentile(np.array([r['ns'][1] for r in a+b])/1.e6,[50,99,100]).tolist(),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'native.json',d)
    for k,v in d['panels']['total'].items():
        print(k,v['hit'],v['legal'],v['stable'],*[len(v[m]) for m in ('saves','displaced','rescues','large_rescues')])
    print(d['advance'],d['cpu'],d['branches'],d['ms'])
