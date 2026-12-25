"""CL1102. Independently refit the online camera correction before each choice."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import inward_play as run,intercept_games_score as old,rolling_mode_score as coverage
from .inward_play import ROOT,ROLES,DECK,fit,digest,train
from .intercept_games_score import review,_read,_write


def rows(games):
    for i,g in enumerate(games):
        refs = iter(g['requests'])
        for leg,pred,keys,label,won in fit.observe(g):
            r = next(refs)
            z = r['revision']
            yield i,leg,pred,keys[0],label,won,z.get('inward')
        assert next(refs,None) is None


def audit(k,games,initial):
    gram = 9.*np.eye(26)
    cross = np.zeros((26,6))
    n = 0
    def write(key,y):
        nonlocal n
        gram[:] += np.outer(key,key)
        cross[:] += np.outer(key,np.clip(y/fit.SCALE,-4.,4.))
        n += 1
    if k in ('fixed','inward'):
        for _,leg,pred,x,y,_,_ in rows(initial):
            if leg and y is not None:
                write(x,y-pred)
    result = []
    for i,leg,pred,x,y,won,logged in rows(games):
        step = np.zeros(6)
        if k=='original' or not leg:
            assert logged is None
        else:
            step = np.clip(x@np.linalg.solve(gram,cross),-2.,2.)*fit.SCALE
            np.testing.assert_allclose(step,logged['delta'],rtol=0.,atol=1.e-10)
            assert logged['n']==n and pred[2]+step[2]>0
        if y is not None and leg:
            result.append(dict(game=i,won=won,n=n,initial=(pred-y).tolist(),corrected=(pred+step-y).tolist()))
            if k in ('inward','cold'):
                write(x,y-pred)
    def stats(r,field):
        if not r:
            return None
        d = abs(np.array([v[field] for v in r]))[:,:3]
        return dict(n=len(r),mae=float(np.mean(d/fit.SCALE[:3])),units=(1000*d.mean(axis=0)).tolist())
    return dict(rows=result,before=stats(result,'initial'),after=stats(result,'corrected'),
                lost=stats([v for v in result if not v['won']],'corrected'))


def comparison(a,b,g,h):
    d = np.subtract(a['scores'],b['scores'])
    trimmed = int(sum(d)-max(0,max(d)))
    motion = a['motion']['speed_jerk_ratio'][1]<=1.1*b['motion']['speed_jerk_ratio'][1]
    return dict(net=int(sum(d)),trimmed=trimmed,better=int(sum(d>0)),worse=int(sum(d<0)),
                first=[review.checks.earlier.first(r,s) for r,s in zip(g,h,strict=True)],
                motion=motion,passed=motion and trimmed>0 and a['median']>=b['median'] and a['zeros']<=b['zeros'])


def main():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as witness
    start = process_time()
    files = {ROOT/'sources.json.gz',ROOT/'PROTOCOL.md',Path(__file__)}
    files.update(Path(m.__file__) for m in (run,old,fit,run.base,run.deck,review,review.checks,
        review.checks.earlier,review.checks.audit,review.checks.audit.audit,review.checks.audit.timing,
        old.wrist,old.wrist.old,witness,coverage,coverage.job,run.replay))
    deck = train.load(DECK,files)['deck']
    assert all(digest(k)==v for k,v in _read(ROOT/'sources.json.gz').items())
    games,stats,updates,cpu = {},{},{},0.
    prior = fit.read(909,'carry',files)
    for i,k in enumerate(ROLES):
        seq,cost = review.verify(ROOT,k,i,files)
        games[k] = seq
        cpu += cost
        for p in (ROOT/k/f'live-{i}.json.gz',ROOT/k/f'replay-{i}.json'):
            files.update(map(Path,_read(p)['pins']))
        assert [g['points'][0]['card'] for g in seq]==deck['assessment']
        review.feedback(seq,'online')
        score = stats[k] = review.summary(seq)
        score['motion'] = old.motion(seq)
        score['coverage'] = coverage.audit(seq,'rolling')
        assert score['motion']['replies']+score['opponent_misses']==score['total']
        updates[k] = audit(k,seq,prior)
        print(k,score['scores'],score['total'],score['median'],score['zeros'],updates[k]['after'])
    diffs = {k:comparison(stats['inward'],stats[k],games['inward'],games[k]) for k in ROLES if k!='inward'}
    d = dict(stats=stats,updates=updates,diffs=diffs,cpu=cpu+process_time()-start,
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    _write(ROOT/'results.json',d)
    print(d['cpu'],[(k,x['net'],x['trimmed'],x['passed']) for k,x in diffs.items()])


if __name__=='__main__':
    main()
