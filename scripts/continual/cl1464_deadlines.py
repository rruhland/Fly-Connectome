"""CL1464 control. Replay original issued increments against modern bodies."""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .cl1464_forks import OLD,ROOT,SOURCE,cpu,digest
from .cl1464_signed import UNIT,constrain


@contextmanager
def instrument(fork):
    """Keep the original motor and flex solver. Substitute motion probes for collisions."""
    src = fork.source()
    before,after = src.index('double gap0='),src.index('face=next; n0=n;')
    src = src[:before]+'''
            // s.elastic encodes the query deadline here, in seconds.
            double now=(s.at+j+f)/30.;
            if (gravity) v[2]-=9.81/600;
            p=p+v*dt;
            // For validation only, propagate the original falling ball.
            V off=s.mu==0?p-next:s.spin;
            double lift=(dot(next-face,n)-dot(off,n-n0))/dt;
            if(now<=s.elastic+1.e-10){
                hits[0]=lift;
                hits[1]=now;
                hits[2]=lift;
                hits[3]=now;
            } else if(now<=s.elastic+.100+1.e-10){
                if(!count) hits[4]=lift;
                count++;
                if(lift>hits[2]) {hits[2]=lift;hits[3]=now;}
            }
            '''+src[after:]
    with patch.object(fork,'source',lambda:src),fork.runtime() as inspect:
        yield inspect


def convert(actions,origin):
    """Reproduce the physical 30 Hz writes, anchored to the new held pose."""
    inc = np.array(actions)[:,:5]*(5.2/60)/UNIT
    assert np.all(inc[1::2]==0)
    np.testing.assert_allclose(inc[2::2],np.rint(inc[2::2]),rtol=0,atol=1e-8)
    target = np.vstack((origin,origin+np.rint(inc[2::2]).cumsum(0)))
    u = [origin]
    for z in target[1:]:
        u.append(constrain(z,u[-1],origin))
    return np.array(u),int(np.any(target!=u,axis=1).sum())


def check(inspect,d):
    q = np.array(d['params'])
    first = d['checks'][0][0]
    q[109] = first[3]
    q[-1] = 0
    lift,t,*_ = inspect(q,d['commands'][:1])[0,0]
    assert abs(t-first[3])<1e-8
    assert abs(lift-first[0])<1e-7
    return abs(lift-first[0])


def probe(inspect,d,tape):
    params = np.array(d['params'])
    params[107] = 0
    events = [x for x in tape['events'] if x['kind']=='contact'][:2]
    end = int(np.ceil((events[-1]['time']+.1)*30))
    u,clips = convert(tape['actions'][:2*end],params[110:115])
    result = dict(clips=clips)
    for condition in ('current','rigid'):
        q = params.copy()
        if condition=='rigid':
            q[[106,130,135]] = 0.
        hits = []
        for x in events:
            q[109] = x['time']-1/480
            q[-4:-1] = np.subtract(x['impact'],x['center'])
            speed,t,peak,late,next_speed = inspect(q,u[None])[0,0]
            assert -1e-8 <= q[109]-t <= 1/600+1e-8
            hits.append(dict(deadline=q[109],speed=speed,after=next_speed,peak=peak,
                             delay=late-q[109],at=t))
        result[condition] = hits
    return result


def main():
    from . import sliding_impact as fork
    prior = ROOT/'results.json'
    src = SOURCE/'cl1434.json'
    ref = ROOT.parent/'cl1461_flight_credit/reference.json'
    files = {Path(__file__),ROOT/'DEADLINES.md',prior,src,ref,Path('tests/test_cl1464_deadlines.py'),
             fork.sim.CPP,fork.CONTACT,Path(fork.__file__)}
    expected = json.loads(prior.read_text())['pins']
    assert digest(src)==expected[str(src)]
    starts = json.loads(src.read_text())['rows']
    rows = []
    with instrument(fork) as inspect:
        error = max(check(inspect,r) for r in starts)
        for i in range(4):
            f = OLD/f'half-{i}.json.gz'
            files.add(f)
            assert digest(f)==expected[str(f)]
            tape = json.loads(gzip.decompress(f.read_bytes()))['record']['tape']
            for d in starts[::8]:
                assert d['offer']==0
                rows.append(dict(source=i,body=d['group'],**probe(inspect,d,tape)))
    paths = {p.resolve().relative_to(Path.cwd()) for p in files}
    out = dict(rows=rows,native=json.loads(ref.read_text())[:2],error=error,cpu=cpu(),
               pins={str(p):digest(p) for p in sorted(paths)})
    print(error,out['cpu'],sum(r['clips'] for r in rows))
    for tag in ('current','rigid'):
        for k in ('speed','peak','after'):
            x = np.array([[v[k] for v in r[tag]] for r in rows])
            print(tag,k,x[:4],np.median(x,axis=0),np.sum(x>.05,axis=0))
    (ROOT/'deadlines.json').write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
