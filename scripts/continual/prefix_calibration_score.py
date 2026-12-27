"""CL1757. Verify active calibration and score paired complete reactive games."""
import json
from pathlib import Path
import sys

from . import prefix_calibration_native as job, prefix_calibration_use as exposure
from . import track_age_score as tables
from .prefix_calibration_native import policy, parent, source, ROOT, check
from .track_age_score import grade

RESULT = ROOT/'results.json'
ROLES = ('ordinary','legacy','early','omit')


def histories(data,template):
    schedule = [(i,role) for i in range(24) for role in job.ROLES]
    rows = data['rows']
    assert [(r['i'],r['role']) for r in rows]==schedule[:len(rows)]
    assert ((data['blocked'] is None and len(rows)==len(schedule)) or
            tuple(data['blocked'][:2])==schedule[len(rows)])
    matched = len(rows)//len(job.ROLES)
    original = source.games()
    old = job.read(parent.PATH)
    old_games = check.earlier()
    assert all(r['source']=='ordinary' for r in old['rows'] if r['role']=='omit')
    prior = {key:parent.History() for key in ROLES}
    verified = {key:[] for key in ROLES}
    ticks = 0
    for i in range((len(rows)+1)//2):
        current = rows[2*i:2*i+2]
        base = original[i]
        choices = job.pool(base,old['branches'],i)
        tasks = [('ordinary',base,None)]
        if i<len(old_games['early']):
            tasks.append(('legacy',old_games['early'][i],None))
        for row in current:
            key = row['source']
            tape = choices[key] if key in choices else data['branches'][key]
            tasks.append((row['role'],tape,row))
        for key,tape,row in tasks:
            role = 'early' if key=='legacy' else key
            actor = parent.make(template,i,prior[key],role)
            assert parent.reissue(actor,tape,data['ready']) is None
            ticks += sum(len(p['obs']) for p in tape['points'])
            assert [v['tick'] for v in actor.requests]==[v['tick'] for v in tape['requests']]
            if row is not None:
                if row['source']==f'{i}-{key}':
                    assert actor.requests==tape['requests']
                policy.retain(prior[key],actor)
                assert policy.describe(prior[key].gain,prior[key].n)==row['kept']
                assert grade.compare(tape,base)['first']==row['first']
            else:
                parent.retain(prior[key],actor)
                if key=='ordinary':
                    assert actor.requests==tape['requests']
            verified[key].append(dict(tape,requests=actor.requests))
    return verified,ticks,matched


def change(a,b):
    result = grade.compare(a,b)
    if result['first'] is not None:
        j = result['leg']-1
        revisions = [g['requests'][j]['revision'] for g in (a,b)]
        result['raw'] = [r.get('decision',{}).get('use',False) for r in revisions]
        result['gain'] = [r['gain'] for r in revisions]
        assert result['raw'][0]!=result['raw'][1] or result['gain'][0]!=result['gain'][1]
    return result


def summarize(games,matched):
    n = matched
    overlap = min(n,len(games['legacy']))
    rows = []
    for i in range(n):
        base,early,omit = (games[key][i] for key in ('ordinary','early','omit'))
        paired = dict(primary=change(early,omit),ordinary=change(early,base),
                      omission_vs_original=change(omit,base))
        if i<overlap:
            paired['legacy'] = change(early,games['legacy'][i])
        rows.append(dict(i=i,id=base['points'][0]['card']['id'],changes=paired,
                         scores={k:g[i]['returns'] for k,g in games.items() if i<len(g)}))
    scores = {k:tables.aggregate(g[:n]) for k,g in games.items() if k!='legacy'}
    previous = {k:tables.aggregate(g[:overlap]) for k,g in games.items()}
    contrasts = {k:grade.summarize([r['changes'][k] for r in rows if k in r['changes']])
                 for k in rows[0]['changes']}
    return dict(n=n,overlap=overlap,rows=rows,scores=scores,overlap_scores=previous,contrasts=contrasts,
                unmatched={k:[g['returns'] for g in series[n:]] for k,series in games.items() if len(series)>n})


def evaluate(paths,template):
    data = job.read(job.PATH)
    assert all(source.digest(p)==h for p,h in data['pins'].items())
    preview = json.loads(check.SCREEN.read_text())
    assert all(source.digest(p)==h for p,h in preview['pins'].items())
    games,ticks,n = histories(data,template)
    stats = summarize(games,n)
    bank,limits = template.player.acquired,template.player.bank.limits
    use = {r:exposure.analyze(games[r][:n],r,bank,limits) for r in job.ROLES}
    paired = zip(use['early']['history'],use['omit']['history'],strict=True)
    equal = [a['kept']==b['kept'] for a,b in paired]
    scores = stats['scores']
    contrasts = stats['contrasts']
    improved = all(contrasts[r]['without_best']>0 for r in ('primary','legacy','ordinary'))
    def rapid(key):
        return scores[key]['motion']['per_second']['encoder_rapid']
    regressed = any(r['scores']['early']==0 and r['scores'][k]>0
                    for r in stats['rows'] for k in ('ordinary','omit'))
    passed = (all(equal) and improved and contrasts['primary']['direct_gain']>=2
              and not contrasts['primary']['direct_loss'] and not regressed
              and rapid('early')<=min(rapid('ordinary'),rapid('omit')))
    pins = {str(p.resolve().relative_to(Path.cwd())):source.digest(p) for p in paths}
    stats.update(pins=pins,checks=use,equal=equal,blocked=data['blocked'],commands=ticks,passed=passed,
                 new=list(data['branches']))
    return stats


def main():
    from . import intercept_games as study
    paths = [job.PATH,check.SCREEN,Path(__file__),Path(grade.__file__),Path(tables.__file__),
             Path(exposure.__file__)]
    with study.context():
        stats = evaluate(paths,study.game.player(None,'carry'))
    with RESULT.open('x') as out:
        json.dump(stats,out,indent=2,allow_nan=False)
        out.write('\n')
    print(stats['n'],stats['commands'],stats['blocked'],sum(stats['equal']),stats['passed'])
    for role,results in stats['scores'].items():
        print(role,results['scores'],results['total'],results['median'],results['motion']['per_second'])
    print(stats['contrasts'])
    for role,g in stats['checks'].items():
        print(role,len(g['decisions']),g['raw'],g['weight'],g['evidence'],g['stats'])
    print(job.cpu())


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
