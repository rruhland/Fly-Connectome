"""CL582. Native replays, public memory accounting and paired pace checks."""
from pathlib import Path
import sys
import numpy as np
from . import return_pace as job,rolling_mode_score as old
from .return_pace import ROOT,ROLES,ALLOCATION,_read,_write,digest,roster
from .rolling_mode_score import review


def first_exchange(g):
    # Competition starts can include replacement serves with no offers.
    p = next(p for p in g['points'] if p['offers'])
    d = p['placements']['delivered'][0]
    result = dict(launch=p['card']['id'],won=d['near_landed'],speed=None)
    if d['near_contact']:
        t = d['near_contact']['time']
        sep = next((e for e in p['events'] if e['kind']=='separation' and
                    e.get('collider')=='learner_racket' and 0<=e['time']-t<=.05),None)
        if sep is not None:
            result['speed'] = float(np.linalg.norm(sep['velocity']))
    if p['offers']>1:
        f = g['requests'][1]['choice']['f']
        result.update(probability=g['requests'][1]['revision']['pace']['p'],
                      approach=float(np.linalg.norm(f[3:])),wide=abs(f[0]),time=f[2],
                      next_won=p['placements']['delivered'][1]['near_landed'])
    return result


def opening(a,b):
    rows = []
    for g,h in zip(a,b,strict=True):
        fast,slow = first_exchange(g),first_exchange(h)
        assert fast['launch']==slow['launch']
        x,y = g['requests'][0],h['requests'][0]
        assert all(x['choice'][k]==y['choice'][k] for k in ('f','key','scores')) and x['tick']==y['tick']
        changed = x['revision']['weight']!=0 and x['revision']['length']<=4 and x['revision']['gain']!=y['revision']['gain']
        rows.append(dict(faster=fast,slower=slow,other_revision=changed))
    paired = [r for r in rows if all(r[k]['speed'] is not None for k in ('faster','slower'))]
    replies = [r for r in paired if all('next_won' in r[k] for k in ('faster','slower'))]
    def delta(group,key):
        d = [r['faster'][key]-r['slower'][key] for r in group]
        return dict(n=len(d),positive=sum(v>0 for v in d),negative=sum(v<0 for v in d),
                    median=float(np.median(d)) if d else None,mean=float(np.mean(d)) if d else None)
    speed = delta(paired,'speed')
    clean = delta([r for r in paired if not r['other_revision']],'speed')
    diff = {k:delta(replies,k) for k in ('probability','approach','wide','time','next_won')}
    return dict(rows=rows,speed=speed,unchanged_revision=clean,next=diff,
                passed=bool(paired and speed['median']>0 and 3*speed['positive']>=2*len(paired)))


def memory(games,role):
    with np.load(job.PATH) as z:
        credit = job.Credit(z['prior'],z['success'])
    doses,shifts,calibration = [],[],[]
    changes = 0
    for i,g in enumerate(games):
        j = 0
        for p in g['points']:
            for k,offer in enumerate(p['placements']['delivered']):
                req = g['requests'][j]
                f = np.array(req['choice']['f'])
                rec = req['revision']['pace']
                prob = credit.predict(f)
                key = credit.key(f,prob)
                shift = credit.shift(key)
                assert rec['n']==credit.count and rec['p']==prob and rec['shift']==shift
                when = round(req['clock'])-14
                rand = job.draw(i,j)
                amount = dict(faster=1.,slower=-1.,random=rand,online=rand+shift)[role]
                if not job.job.revise.K<=when<=32:
                    amount = 0.
                assert rec['when']==when and amount==rec['dose']
                if 'coeff' in rec:
                    assert np.linalg.norm(rec['coeff'])<=abs(amount)+1.e-12
                    changes += 1
                doses.append(amount)
                shifts.append(shift)
                won = offer['near_landed']
                calibration.append((prob-float(won))**2)
                j += 1
                if role=='online':
                    next_p = None
                    if won:
                        next_p = (credit.predict(g['requests'][j]['choice']['f'])
                                  if k+1<p['offers'] else credit.mean)
                    credit.write(key,prob,amount,next_p)
        assert j==len(g['requests'])
    # The last terminal loss awaits the next start in the actual player.
    return dict(used=changes,issued=len(doses),mean_dose=float(np.mean(doses)),
                shifts=[float(np.mean(v)) for v in np.array_split(shifts,4)],
                brier=float(np.mean(calibration)),consumed=games[-1]['requests'][-1]['revision']['pace']['n'])


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),ALLOCATION,job.TRACE,job.PATH}
    files.update(Path(m.__file__) for m in (job,old,review,review.checks,review.checks.audit,
        review.checks.audit.audit,review.checks.earlier,review.checks.audit.timing))
    allocation = _read(ALLOCATION)
    assert all(digest(k)==v for d in (allocation,_read(job.TRACE)) for k,v in d['pins'].items())
    stats,series,details = {},{},{}
    cpu = _read(job.TRACE)['cpu']
    for i,role in enumerate(ROLES+('rolling',)):
        games,cost = review.verify(roster.ROOT if role=='rolling' else ROOT,role,i%4,files)
        if role!='rolling':
            cpu += cost
        assert [g['points'][0]['card'] for g in games]==allocation['deck']['assessment']
        series[role] = games
        s = stats[role] = review.summary(games)
        d = details[role] = old.audit(games,role)
        d['short'] = review.feedback(games,role)
        if role!='rolling':
            d['learning'] = memory(games,role)
        assert d['counts']['replies']==s['total']-s['opponent_misses']
        print(role,*(s[k] for k in ('total','median','max','zeros','scores','halves','opponent_misses')),d.get('learning'))
    contrasts = {k:review.checks.contrast(series['online'],series[k],False) for k in series if k!='online'}
    for k,c in contrasts.items():
        print(k,{a:v for a,v in c.items() if a!='rows'})
    change = opening(series['faster'],series['slower'])
    print({k:v for k,v in change.items() if k!='rows'})
    new = stats['online']
    learning = all(new['median']>stats[k]['median'] and new['zeros']<=stats[k]['zeros'] and
                   min(contrasts[k]['halves'])>0 and contrasts[k]['without_best']>0 for k in ('rolling','random'))
    passed = learning and new['total']>max(stats[k]['total'] for k in ('slower','faster'))
    print(passed,cpu)
    _write(ROOT/'results.json',dict(stats=stats,details=details,contrasts=contrasts,passed=passed,
           opening=change,cpu=cpu,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
