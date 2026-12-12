"""Is it safe to use the opening correction on the rest of the rally?"""
from multiprocessing import get_context
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt729_bounce_native as N
from .tt4_transfer_trial import _read,_write,_hash

B,T,H = N.B,N.B.T,N.B.T.H
ROOT = Path('artifacts/tt730_following_reflex')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    N.check()
    H.check()
    assert _read(N.ROOT/'summary.json')['stats']['advance']
    files = [Path(__file__),Path(T.__file__),Path(H.__file__),Path(B.__file__),N.PLAN,
             B.MODEL,N.ROOT/'summary.json',H.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT712 later offers only, after separating 48 opening lessons. Estimate the effect '
        'of frozen TT728 vs ordinary on unchanged approaches with TT670. Report net and gross '
        'losses including the entrances after opponent misses. These are historical trajectories.',
        gate='Extend beyond the opening delivery of a point only with positive net in each '
        'following group and <=1% spoiled. Use only on point openings otherwise.'))


def worker(pair):
    start = process_time()
    r,fit = pair
    h = r['history'][:25]
    d = B.shift(h[:21],fit,'bounce')
    y = T.evaluate(h,np.array(r['approach']),[np.zeros_like(d),d],T.U.actor)
    return dict(case=r['case'],grades=y,fire=B.when(h),cpu=process_time()-start)


def stats(rows):
    a,b = np.array([v['grades'] for v in rows])[:,:,1].T.astype(bool)
    n = len(a)
    return dict(n=n,ordinary=int(sum(a)),bounce=int(sum(b)),saves=int(sum(~a&b)),losses=int(sum(a&~b)),
                correct=int(sum(a==[v['case']['paid'] for v in rows])),
                advance=bool(sum(b)>sum(a) and sum(a&~b)<=.01*n))


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    fit = _read(B.MODEL)
    T.E.F.compiled()
    out = {}
    with get_context('fork').Pool(4,initializer=T.U.init) as pool:
        for k in ('practice','transfer'):
            data,meta = H.collect(k)
            assert meta['files']==_read(H.ROOT/'summary.json')['results'][k]['files']
            games = {}
            cases = []
            for v in data:
                if v['first']:
                    continue
                c = v['case']
                f = c['origin']
                if f not in games:
                    games[f] = _read(Path(f))
                u = games[f]['points'][c['point']]['actions']
                t = v['onset']
                assert T.digest_json(u[:t+10])==v['prefix']
                cases.append((dict(v,approach=u[t:t+10]),fit))
            out[k] = pool.map(worker,cases,chunksize=3)
    following = {k:stats([r for r in v if r['case']['leg']]) for k,v in out.items()}
    rows = sum(out.values(),[])
    restarts = [r for r in rows if not r['case']['leg']]
    summary = dict(following=following,restarts=stats(restarts) if restarts else None,
                   extend=all(v['advance'] for v in following.values()),cpu=sum(r['cpu'] for r in rows))
    print(summary)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),summary=summary,rows=out))


if __name__=='__main__':
    design() if sys.argv[1]=='design' else run()
