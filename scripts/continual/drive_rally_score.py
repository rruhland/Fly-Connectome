"""CL620. Verify completed games and localize the cost of drive changes."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import drive_rally as study,rolling_mode_score as old
from .drive_rally import ROOT,ROLES,digest,_read,_write
from .rolling_mode_score import review


def compare(a,b):
    rows = []
    for g,h in zip(a,b,strict=True):
        diff = review.checks.earlier.first(g,h)
        first = next(([j,t] for j,(p,q) in enumerate(zip(g['points'],h['points']))
                      for t,(u,v) in enumerate(zip(p['actions'],q['actions']))
                      if np.max(np.abs(np.subtract(u,v)))>1.e-6),None)
        rows.append(dict(material=first,id=g['points'][0]['card']['id'],change=diff,score=g['returns'],
                         other=h['returns'],delta=g['returns']-h['returns']))
    d = [r['delta'] for r in rows]
    mid = len(d)//2
    halves = [sum(d[:mid]),sum(d[mid:])]
    saves = sum(r['score']>0 and r['other']==0 for r in rows)
    lost = sum(r['score']==0 and r['other']>0 for r in rows)
    without = sum(d)-max([0]+d)
    passed = sum(d)>=2 and min(halves)>=0 and without>0 and saves>=lost
    return dict(delta=sum(d),without_best=without,halves=halves,opening_saves=saves,
                opening_losses=lost,passed=passed,rows=rows)


def tracking(games,traces):
    rows = []
    first = []
    for i,(g,paths) in enumerate(zip(games,traces,strict=True)):
        flat = [v for path in paths for v in path]
        opening = g['requests'][0]['tick']
        first.append(dict(id=g['points'][0]['card']['id'],tick=opening,gain=flat[opening][0],
                     estimate=flat[opening][1],after=flat[opening+7][1],
                     idle=max(abs(x) for r in flat[:opening] for x in r[2])))
        tick = 0
        last = None
        for p,segment in zip(g['points'],paths,strict=True):
            for (gain,estimate,sent,center,back),obs,applied in zip(segment,p['obs'],p['actions'],strict=True):
                assert gain==study.setting(i,tick)
                np.testing.assert_array_equal(applied[:5],np.clip(np.array(sent)*gain,-.8,.8))
                moving = max(map(abs,sent))>1.e-6
                if last!=gain:
                    count = 0
                if moving:
                    rows.append(dict(game=i,age=count,back=back,gain=abs(estimate-gain),
                                     reference=float(np.abs(np.subtract(center,obs[3])).mean())))
                    count += 1
                last = gain
                tick += 1
    def stats(a):
        if not a:
            return dict(n=0)
        return dict(n=len(a),gain=float(np.mean([r['gain'] for r in a])),
                    reference=float(np.mean([r['reference'] for r in a])))
    return dict(first=first,moving=stats(rows),recovery=stats([r for r in rows if r['back']]),
                active=stats([r for r in rows if not r['back']]),
                curve=[stats([r for r in rows if lo<=r['age']<hi])
                       for lo,hi in ((0,1),(1,4),(4,8),(8,16),(16,1000))])


def report():
    from scripts.experimental import tt1188_switch_witness as witness
    start = process_time()
    files = {ROOT/'PROTOCOL.md',study.baseline.ALLOCATION,Path(__file__)}
    files.update(Path(m.__file__) for m in (study,old,review,witness,review.checks,
                    review.checks.audit,review.checks.earlier,review.checks.audit.audit,review.checks.audit.timing))
    games,summary = {},{}
    cpu = 0.
    for i,k in enumerate(ROLES):
        paths = [ROOT/k/f'live-{i}.json.gz',ROOT/k/f'replay-{i}.json']
        files.update(paths)
        d,proof = map(_read,paths)
        for obj in (d,proof):
            assert all(digest(f)==v for f,v in obj['pins'].items())
            cpu += obj['cpu']
        g = games[k] = d['games']
        assert len(g)==study.N and d['role']==k
        for game,proofs in zip(g,proof['proofs'],strict=True):
            assert game['complete'] and game['points'][-1]['reason']=='arm_fault'
            assert game['returns']==game['points'][-1]['closing_count']
            for p,r in zip(game['points'],proofs,strict=True):
                assert witness.digest_json(p['events'])==r['events']
                assert witness.digest_json(p['placements'])==r['placements']
                assert r['count']['closing']==p['closing_count']
        review.feedback(g,'online')
        result = summary[k] = review.checks.statistics(g)
        result.pop('blocks')
        result.update(variation=old.audit(g,'rolling'),tracking=tracking(g,d['traces']))
        print(k,result['scores'],result['total'],result['median'],result['zeros'],result['tracking'])
    contrasts = {k:compare(games['carry'],games[k]) for k in ROLES[1:]}
    print({k:(c['delta'],c['without_best'],c['halves'],c['passed']) for k,c in contrasts.items()})
    _write(ROOT/'results.json',dict(cpu=cpu+process_time()-start,summary=summary,contrasts=contrasts,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()
