"""CL1408. Independent geometric diagnosis of the end of a powered run."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import pitch_space as source, next_flight as play
from .pitch_space import fork

ROOT = Path('artifacts/cl1408_edge_axis')


@contextmanager
def crossings():
    # Use a second, independent pass for diagnostics. Leave the physics intact.
    cpp = fork.source()
    old = 'if(r>.076) return count;'
    assert cpp.count(old)==1
    cpp = cpp.replace(old,'''if(r>.076) {
        if(count<limit){
            auto miss=hits+5*count;
            V X={n[2]/h,0,-n[0]/h};
            V Y={n[1]*X[2],n[2]*X[0]-n[0]*X[2],-n[1]*X[0]};
            miss[0]=0; miss[1]=0; miss[2]=dot(off,X);
            miss[3]=(s.at+j+f)*(1./30); miss[4]=dot(off,Y);
        }
        return count;
    }''')
    # Existing hit[1] tracks rise, replace only the unused speed and height
    # channels and suppress the rise accumulator on this second pass.
    cpp = cpp.replace('hit[1]=std::max(hit[1],p[2]-hit[4]);','')
    old = 'hit[0]=lift; hit[1]=0; hit[2]=r; hit[3]=now; hit[4]=p[2];'
    assert cpp.count(old)==1
    cpp = cpp.replace(old,'hit[0]=v[0]; hit[1]=v[1]; hit[2]=dot(off,X); hit[3]=now; hit[4]=dot(off,Y);')
    with patch.object(fork,'source',lambda:cpp),fork.runtime() as run:
        yield run


def load():
    archive = json.loads(source.DATA.read_text())
    active = {r['seed']:r for r in archive['rows']}
    for name in play.GROUPS:
        for g in range(4):
            with gzip.open(play.ROOT/name/'local'/f'part-{g}.json.gz') as f:
                for row in json.load(f)[:8]:
                    r = active[row['seed']]
                    assert name==r['history']
                    yield r,row


def measure(r,row,test,where):
    d = dict(seed=r['seed'],name=r['history'],g=r['group'],offer=r['offer'],level=r['level'])
    if 'params' not in r:
        return dict(d,reason='inactive',runs=0,flight=[])
    args = r['params'],r['commands'][:1]
    hits = test(*args)[0]
    z = where(*args)[0]
    n = len(r['checks'][0])
    np.testing.assert_allclose(hits[:n],r['checks'][0],atol=1.e-7,rtol=0)
    np.testing.assert_allclose(np.hypot(z[:n,2],z[:n,4]),hits[:n,2],atol=1.e-7,rtol=0)
    np.testing.assert_array_equal(z[:n,3],hits[:n,3])
    np.testing.assert_allclose(z[:n,:2],[c['outgoing'][:2] for c in row['contacts'][:n]],atol=1.e-7,rtol=0)
    runs = int(np.cumprod((hits[1:,0]>.05)&(hits[1:,1]>=.045)).sum())
    i = runs+1
    if i<n:
        reason = 'low' if hits[i,1]<.045 else 'speed'
    elif i<len(z) and z[i,3]>0:
        reason = 'handle' if abs(z[i,4])>=abs(z[i,2]) else 'across'
    else:
        reason = 'other'
    trip = []
    for j,(vx,vy,x,t,y) in enumerate(z[:4]):
        if not t:
            break
        ref = z[j-1,3] if j else 0
        seen = [a['obs']['now'] for a in row['trace'] if a['started'] and not a['stopped'] and
                ref<=a['obs']['now']<t and a['obs']['samples']]
        hand = [a['obs']['now'] for a in row['trace'] if a['started'] and not a['stopped'] and
                ref<=a['obs']['now']<t and any(b and b.get('ball') for b in a['obs'].get('hand',[]))]
        trip.append(dict(x=x*1000,y=y*1000,hit=j<n,vx=vx,vy=vy,at=t,lead=(t-seen[0])*30 if seen else None,
                         side=len(seen),wrist=len(hand),remaining=r['length']+r['params'][107]-30*t,
                         rise=hits[j,1]*1000,speed=hits[j,0]))
    return dict(d,runs=runs,reason=reason,flight=trip)


def stats(rows):
    result = {}
    for i in range(4):
        cases = [r for r in rows if r['runs']==i]
        counts = {k:sum(r['reason']==k for r in cases) for k in ('inactive','low','speed','handle','across','other')}
        result[i] = counts
    return result


def main():
    t = process_time()
    src = ROOT.parent/'cl1407_servo_review/results.json'
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),*map(Path,json.loads(src.read_text())['pins'])}
    with fork.runtime() as test,crossings() as where:
        rows = [measure(r,z,test,where) for r,z in load()]
    summary = {name:stats([r for r in rows if r['name']==name]) for name in play.GROUPS}
    print(summary)
    d = dict(rows=rows,stats=summary,cpu=process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
