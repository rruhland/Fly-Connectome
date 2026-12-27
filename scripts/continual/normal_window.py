"""CL1672. Windowed surface-normal intervention on fixed public histories."""
from contextlib import contextmanager
import ctypes as ct
import gzip
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from .normal_window_capture import ROOT, INPUT, timing, common, cpu_time, pins
from .drop_timing import fork

BATCH, ROUNDS = 96, 20
RAD = np.pi/180
RATES = np.arange(-8, 9)
WINDOW = .020


def instrument():
    """Additional output buffer only. Store the first failed disk crossing with negative time."""
    cpp = fork.source()
    replacements = {
        'double* hits,int limit) {': 'double* hits,int limit,double center,double* aux) {',
        'Q q=s.ready;': 'Q q=s.ready, prevAngles{};',
        'double gap0=dot(p-face,n0)-.026;': '''
            const double stamp=(s.at+j+f)*(1./30);
            const double half=.020;
            const double width=std::min(stamp,center+half)-std::max(stamp-dt,center-half);
            const V dn=n-n0;
            const double om=2*asin(.5*sqrt(dot(dn,dn)/dot(n,n)))/dt/rad;
            const double pitch=(prevAngles[1]+prevAngles[2]+prevAngles[3]-a[1]-a[2]-a[3])/dt/rad;
            prevAngles=a;
            if(width>0){
                aux[0]+=width;
                aux[1]+=om*om*width;
                aux[2]+=std::abs(pitch)*width;
                aux[3]=std::max(aux[3],om);
            }
            double gap0=dot(p-face,n0)-.026;''',
        'if(r>.076) return count;': '''if(r>.076){
                    if(count<limit){hits[5*count+2]=r;hits[5*count+3]=-stamp;}
                    return count;
                }''',
        'auto hit=hits+5*count++;': '''
                    auto meta=aux+4+count*10;
                    meta[0]=n[0]; meta[1]=n[1]; meta[2]=n[2]; meta[3]=om;
                    meta[4]=pitch; meta[5]=speed; meta[6]=(next[2]-face[2])/dt;
                    meta[7]=v[0]; meta[8]=v[1]; meta[9]=v[2];
                    auto hit=hits+5*count++;''',
        'int limit,double* out){': 'int limit,double* out,double center,double* aux){',
        'len,out+i*5*limit,limit);': 'len,out+i*5*limit,limit,center,aux+i*(4+10*limit));'
    }
    for old, new in replacements.items():
        assert cpp.count(old) == 1
        cpp = cpp.replace(old, new)
    return cpp


@contextmanager
def runtime():
    with TemporaryDirectory() as tmp:
        library = Path(tmp)/'observe.so'
        subprocess.run(['c++', '-O3', '-std=c++17', '-ffp-contract=off', '-shared', '-fPIC',
                        '-x', 'c++', '-', '-o', str(library)], input=instrument(), text=True, check=True)
        fun = ct.CDLL(str(library)).impact
        vec = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        fun.argtypes = [vec, vec, ct.c_int, ct.c_int, ct.c_int, vec, ct.c_double, vec]
        fun.restype = None

        def observe(p, tapes, center):
            p = np.ascontiguousarray(p, float)
            u = np.ascontiguousarray(tapes, float)
            assert p.shape == (142,) and u.ndim == 3 and u.shape[2] == 5
            assert np.isfinite(u).all() and np.isfinite(p).all() and np.all(np.diff(p[58:106:4]) > 0)
            n, steps, _ = u.shape
            out = np.zeros((n, 16, 5))
            signal = np.zeros((n, 164))
            fun(p, u, n, steps, 16, out, center, signal)
            return out, signal[:, :4], signal[:, 4:].reshape(n, 16, 10)
        yield observe


def slots(r, cut, last):
    """Backward reachability from the archived endpoint in each pitch coordinate."""
    x = r['tape'][:, 1:4]
    origin = x[0]
    limits = np.maximum(-34, origin-34), np.minimum(34, origin+34)
    p = np.arange(-34, 35)[:, None]
    v = RATES[None, :]
    nxt = p+v
    coast = nxt+np.sign(v)*np.maximum(0, abs(v)-4)
    valid = (coast >= limits[0][:, None, None]) & (coast <= limits[1][:, None, None])
    ok = (p == x[last, :, None, None]) & (v == (x[last]-x[last-1])[:, None, None])
    allowed = {}
    for j in range(last, cut-1, -1):
        choices = ok[:, np.clip(nxt+34, 0, 68), v+8] & valid & (abs(v) <= r['caps'][j])
        lo = np.where(choices, v, 100).min(axis=2)
        hi = np.where(choices, v, -100).max(axis=2)
        # Never interpolate between disconnected integer sets.
        assert np.all(choices == ((v >= lo[:, :, None]) & (v <= hi[:, :, None])))
        allowed[j] = lo, hi
        a = r['accel'][j]
        ok = (v >= lo[:, :, None]-a) & (v <= hi[:, :, None]+a)
    return allowed


def project(r, slots, wanted):
    """Nearest permitted rate with a feasible path back to the original tape."""
    u = np.broadcast_to(r['tape'], (len(wanted), *r['tape'].shape)).copy()
    start, end = min(slots), max(slots)
    pos = u[:, start-1, 1:4]
    rate = pos-u[:, start-2, 1:4]
    idx = np.arange(3)
    for i, j in enumerate(range(start, end+1)):
        a = r['accel'][j]
        lo, hi = slots[j]
        rate = np.clip(np.rint(wanted[:, i]).astype(int), np.maximum(lo[idx, pos+34], rate-a),
                       np.minimum(hi[idx, pos+34], rate+a))
        pos = pos+rate
        u[:, j, 1:4] = pos
    assert np.all(u[:, end-1:end+1] == r['tape'][end-1:end+1])
    return u


def propose(rng, r, allowed, elite):
    start, end = min(allowed), max(allowed)
    base = np.diff(elite[:, start-1:end+1, 1:4], axis=1)
    count, length = len(elite), end-start+1
    wants = base[rng.integers(count, size=BATCH)].astype(float)
    noise = rng.normal(size=(BATCH, length+2, 4))
    noise = (noise[:, :-2]+2*noise[:, 1:-1]+noise[:, 2:])/np.sqrt(6.)
    noise = noise[:, :, :3]+.4*noise[:, :, 3:]
    size = rng.choice([.6, 1., 2., 3., 5.], size=(BATCH, 1, 1))
    t = np.arange(length)[None, :, None]
    origin = rng.integers(0, length-2, size=(BATCH, 1, 1))
    support = rng.integers(1, 7, size=origin.shape)
    mask = (t >= origin) & (t < origin+support)
    mask[::3] = True
    wants += size*noise*mask
    wants[:count] = base
    return project(r, allowed, wants)


def clean(h):
    return np.where(h[..., 3:4] < 0, 0., h)


def discrepancies(a, b):
    """Columns are lift, contact radius, clock, height, normal x/y/z."""
    scalar = abs(a[..., :4]-b[..., :4])/[.010, .003, .0035, .002]
    angle = np.linalg.norm(a[..., 4:]-b[..., 4:], axis=-1)/(2*np.sin(.15*RAD/2))
    return np.maximum(scalar.max(-1), angle)


def effort(u, start, last):
    rates = np.diff(u[:, start-2:last+1, 1:4], axis=1)
    return np.column_stack([np.sqrt(np.mean(np.square(x), axis=(1, 2)))
                            for x in (rates[:, 1:], np.diff(rates, axis=1))])


def choose(features, speeds, costs):
    """Widest direct angular contrast among mutually matched alternatives."""
    order = np.argsort(speeds, kind='stable')
    low = order[0]
    high = order[-1]
    best = low, low
    span = 0.
    for i in order:
        if speeds[high]-speeds[i] <= span:
            break
        js = order[speeds[order]-speeds[i] > span]
        admitted = np.all(np.maximum(costs[js], costs[i]) <=
                          np.minimum(costs[js], costs[i])*[1.10, 1.15]+1.e-10, axis=1)
        js = js[admitted]
        js = js[discrepancies(features[js], features[i]) <= 1.]
        if len(js):
            best = i, js[-1]
            span = speeds[best[1]]-speeds[i]
    return [0, low, high, *best]


def pool(r, i, observe):
    base = r['tape']
    start = r['start'] if not i else max(r['start'], common.first_read(r, r['expected'][i-1][3]))
    center = r['expected'][i][3]
    last = min(common.first_read(r, center)+4, r['stop']-1)
    assert start >= 2 and last-start >= 2
    allowed = slots(r, start, last)
    rng = np.random.default_rng([1672, r['seed'], i])
    elite = base[None]
    accepted = []
    for step in range(ROUNDS):
        u = propose(rng, r, allowed, elite)
        h, w, m = observe(r['params'], u, center)
        raw = h[:, i]
        feats = np.column_stack([raw[:, [0, 2, 3, 4]], m[:, i, :3]])
        if step == 0:
            target = feats[0].copy()
            assert np.array_equal(u[0], base)
        complete = abs(w[:, 0]-2*WINDOW) < 1.e-10
        speed = np.sqrt(w[:, 1]/(2*WINDOW))
        n = common.score(clean(h), r['deadline'])[0]
        valid = complete & (raw[:, 3] > 0) & (raw[:, 3] < r['deadline']) & (n >= min(i, r['score']))
        err = discrepancies(feats, target)
        good = valid & (err <= 1.)
        if good.any():
            accepted.append((u[good], feats[good], speed[good]))
        penalty = np.maximum(err-1., 0.)+10*(~valid)
        keep = [0]
        for sign in (-1, 1):
            score = speed*sign-12*penalty-.02*err
            order = np.argsort(-score, kind='stable')
            _, unique = np.unique(score[order], return_index=True)
            keep.extend(order[np.sort(unique)[:8]].tolist())
        elite = u[list(dict.fromkeys(keep))]
    assert accepted
    u, feats, speed = (np.concatenate(a) for a in zip(*accepted))
    _, idx = np.unique(u[:, start:last+1, 1:4], axis=0, return_index=True)
    idx.sort()
    u, feats, speed = u[idx], feats[idx], speed[idx]
    cost = effort(u, start, last)
    ix = choose(feats, speed, cost)
    chosen = u[ix]
    assert np.array_equal(chosen[0], base)
    for tape in chosen:
        common.check(r, start, tape)
        assert np.array_equal(tape[last-1:], base[last-1:])
    out, w, m = observe(r['params'], chosen, center)
    np.testing.assert_array_equal(np.sqrt(w[:, 1]/(2*WINDOW)), speed[ix])
    if i:
        assert np.all(out[:, :i, 3:] == out[0, :i, 3:])
        assert np.all(m[:, :i] == m[0, :i])
    return dict(seed=r['seed'], mode=r['player'], i=i, center=center, cut=start, last=last,
                n=len(u), pitch=chosen[:, start:last+1, 1:4].tolist(), speed=speed[ix].tolist(),
                cost=cost[ix].tolist(), features=feats[ix].tolist(), at=m[:, i].tolist(),
                window=w.tolist(), target=out[:, i].tolist())


def cases():
    record = json.loads(gzip.decompress(INPUT.read_bytes()))
    assert pins(map(Path, record['pins'])) == record['pins']
    for r in record['rows']:
        r['tape'] = np.array(r['tape'])
        yield r


def main():
    files = [INPUT, ROOT/'PROTOCOL.md', Path(__file__), Path(common.__file__), Path(fork.__file__),
             fork.sim.CPP, fork.CONTACT]
    rows = []
    with runtime() as observe:
        for r in cases():
            if r['start'] is None:
                continue
            for i, h in enumerate(r['expected'][:3]):
                if h[3] < r['deadline']:
                    rows.append(pool(r, i, observe))
            print(r['player'], r['seed'], [(x['i']+1, x['n'], np.round(x['speed'], 1).tolist())
                  for x in rows[-3:] if x['seed'] == r['seed']], round(cpu_time(), 2), flush=True)
    result = dict(rows=rows, rounds=ROUNDS, batch=BATCH, pins=pins(files), cpu=cpu_time())
    with (ROOT/'choices.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
