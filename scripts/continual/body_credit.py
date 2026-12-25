"""CL1060. Counterfactual inference under identical observations and sent actions."""
from pathlib import Path
from statistics import mean
from time import process_time
import numpy as np
from . import body_games as live
from .body_games import source,GRID,PITCH,digest,worker,base,ORDER

ROOT = Path('artifacts/cl1060_body_credit')
METHODS = (*live.ROLES,'identified')


def history(d,seeds,limits):
    past,rows = [],[]
    stride,lo,hi = limits[:,PITCH]
    broad = np.tile(base.prior()[:,None],(1,3))
    for i,(g,traces) in enumerate(zip(d['games'],d['traces'],strict=True)):
        which = ORDER[i]
        actual = source.strength(which)[PITCH]
        banks = dict(carry=seeds+past,table=past,fixed=seeds,reset=[],identified=[seeds[which]])
        priors = {k:np.stack([broad]+[.9*m+.1*broad for m in v]) for k,v in banks.items()}
        likelihood = np.ones_like(broad)
        steps,first = [],g['requests'][0]['tick']
        tick = 0
        for p,trace in zip(g['points'],traces,strict=True):
            refs = np.tile(p['obs'][0][3][PITCH],(len(GRID),1))
            last = None
            for obs,(sent,estimated,center,_) in zip(p['obs'],trace,strict=True):
                z = base.encoder(obs[2][PITCH])
                if last is not None:
                    err = (z-last-np.clip(refs-last,-.045,.045))/.006
                    likelihood /= 1.+err**2
                    likelihood /= likelihood.max(axis=0)
                last = z
                u = np.array(sent[PITCH])
                if np.max(abs(u))>1.e-6:
                    metrics = {}
                    for k,prior in priors.items():
                        prob = live.posterior(prior,likelihood)
                        gain = prob.T@GRID
                        guess = np.sum(prob*refs,axis=0)
                        if k==d['role']:
                            np.testing.assert_array_equal(estimated,gain)
                            np.testing.assert_array_equal(center,guess)
                        # Evaluator only. Estimates are complete before reading the actual reference.
                        err = np.rad2deg(guess-np.array(obs[3][PITCH]))
                        metrics[k] = [float(np.mean(abs(gain-actual))),float(np.mean(abs(err)))]
                    steps.append((tick-first,metrics))
                refs = np.clip(refs+stride*np.clip(GRID[:,None]*u,-.8,.8),lo,hi)
                tick += 1
        past.append(likelihood/likelihood.sum(axis=0))
        assert steps[0][0]>=0
        spans = dict(initial=steps[:4],next=steps[4:16],later=steps[16:],
                     opening=[a for a in steps if a[0]<20])
        stats = {s:{k:np.mean([m[k] for _,m in v],axis=0).tolist() for k in METHODS} for s,v in spans.items()}
        terminal = (past[-1].T@GRID).tolist()
        rows.append(dict(i=i,actual=actual.tolist(),terminal=terminal,n=len(steps),stats=stats))
    return rows


def grade(data):
    def error(key,i,r):
        return float(np.mean(abs(r[key][i]-np.array(r['actual'])[i])))
    def one(v):
        return {s:{k:np.mean([r['stats'][s][k] for r in v],axis=0).tolist() for k in METHODS}
                for s in v[0]['stats']}
    launches = [one([rows[i] for rows in data.values()]) for i in range(len(ORDER))]
    summary = one(sum(data.values(),[]))
    comparison = {s:[sum(m[s]['carry'][j]<m[s]['fixed'][j] for m in launches) for j in (0,1)]
                  for s in summary}
    last = [mean(error('terminal',j,r) for rows in data.values() for r in rows) for j in range(3)]
    return dict(summary=summary,better=comparison,terminal=last,launches=launches)


def common(groups):
    out = []
    for games in zip(*[d['games'] for d in groups.values()],strict=True):
        t = games[0]['requests'][0]['tick']
        assert all(g['requests'][0]['tick']==t for g in games)
        x = np.array([[u[:5] for p in g['points'] for u in p['actions']][t:t+20] for g in games])
        start = next((j for j in range(20) if np.ptp(x[:,j],axis=0).max()>1.e-6),20)
        out.append(dict(prefix=start,span=float(np.max(np.ptp(x,axis=0)))))
    return out


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(live.__file__),Path(base.__file__),
             Path(source.__file__),Path(source.engine.motor.__file__),Path(source.job.__file__)}
    paths = {k:live.ROOT/k/f'live-{i}.json.gz' for i,k in enumerate(live.ROLES)}
    files.update(paths.values())
    groups = {k:worker._read(p) for k,p in paths.items()}
    limits = source.engine.motor.Motor(False).limits
    seeds = live.lessons(files)
    data = {k:history(d,seeds,limits) for k,d in groups.items()}
    result = grade(data)
    result.update(common=common(groups),data=data,cpu=process_time()-begin,
                  pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    worker._write(ROOT/'results.json',result)
    print(result['summary'],result['better'],result['terminal'],result['cpu'])


if __name__=='__main__':
    main()
