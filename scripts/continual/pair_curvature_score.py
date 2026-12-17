"""CL421. Held test using only existing CL419 motion and outcomes."""
from pathlib import Path
from time import process_time
import numpy as np
from . import pair_curvature as skill,ball_request_trials as source,drive_observer as sensor
from .ball_request_trials import digest,_read,_write

ROOT = Path('artifacts/cl421_pair_curvature')


def rows(panel,files):
    out = []
    for slot in (2*panel,2*panel+1):
        path = source.ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        out.extend(d['rows'])
    return out


def arrays(rows):
    values = []
    for r in rows:
        base = 6+int(r['sign']==1)
        use = [j for j in range(12) if j!=3]
        u = np.array(r['commands'])[:,:18].reshape(12,-1)
        q = sensor.encoder(np.array(r['encoders'])[:,[5,11,17]]).reshape(12,-1)
        np.testing.assert_array_equal(u[2],u[3])
        np.testing.assert_array_equal(q[2],q[3])
        assert min(v.get('tick',100) for v in r['outcomes'])>18.
        y = np.array([bool(v['side']) for v in r['outcomes']],float)
        values.append((np.r_[r['f'],r['sign']],q[use]-q[base],u[use]-u[base],y[use]))
    return tuple(map(np.stack,zip(*values)))


def report():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(skill.__file__),Path(sensor.__file__),Path(source.__file__)}
    a,b = [rows(k,files) for k in range(2)]
    assert {r['id'] for r in a}.isdisjoint(r['id'] for r in b)
    inputs = [arrays(a),arrays(b)]
    groups = [skill.evaluate(inputs[1-i],inputs[i]) for i in range(2)]
    pooled = {k:float(np.mean([w for g in groups for w in g['scores'][k]['credit']])) for k in skill.ROLES}
    success = all(g['scores']['quadratic']['mean']>max(.5,g['scores']['shuffled']['mean'])
                  and g['reconstruction']>=.5 for g in groups)
    advance = success and pooled['quadratic']>=.54 and pooled['quadratic']>pooled['linear']
    return dict(groups=groups,pooled=pooled,advance=advance,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for g in d['groups']:
        print(len(g['mixed']),g['reconstruction'],{k:v['mean'] for k,v in g['scores'].items()})
    print(d['pooled'],d['advance'],d['cpu'])
