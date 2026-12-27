"""CL1751. Reconstruct every active history and distinguish direct and later gains."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

from . import forecast_competition_score as grade, track_age_native as run
from .track_age_native import ROOT, screen

RESULT = ROOT/'results.json'
ROLES = ('ordinary',*run.ROLES)


def aggregate(games):
    sequence = [g['returns'] for g in games]
    grades = [grade.judge(g) for g in games]
    return dict(total=sum(sequence),scores=sequence,first=sequence[0],first_five=sum(sequence[:5]),
                median=float(np.median(sequence)),zeros=sequence.count(0),best=max(sequence),
                offers=sum(r['offers'] for r in grades),fallback=sum(r['fallback'] for r in grades),
                opponent_misses=sum(r['partner_faults'] for r in grades),
                terminal_contacts=sum(r['contact'] for r in grades),
                terminals=dict(Counter(r['terminal'] for r in grades)),
                motion=grade.summary_motion([grade.full_motion(g) for g in games]))


def audit_learning(games,role):
    evidence = list(screen.schedule(games))
    labels = 0
    decisions = []
    for row in evidence:
        r = next(r for r in games[row['i']]['requests'] if r['tick']==row['t'])
        v = r['revision']
        if row.get('decisions'):
            d = row['decisions'][role]
            assert d==v['decision'] and d['n']==labels
            decisions.append(dict(i=row['i'],uid=row['uid'],leg=row['leg'],tick=row['t']+4,
                                  age=row['age'],gain=v['gain'],errors=row.get('errors'),**d))
        else:
            assert 'decision' not in v
        if 'credit' in row and (role=='early' or not row['earlier']):
            assert v['teaching']==dict(credit=row['credit'],earlier=row['earlier'])
            labels += 1
        else:
            assert 'teaching' not in v
    return dict(decisions=decisions,labels=labels,raw=sum(r['use'] for r in decisions))


def exchange(template,i,agent,history,donor,tape,ready):
    prior = deepcopy(history)
    prior.gain = deepcopy(donor)
    participant = run.make(template,i,prior,agent)
    first = run.reissue(participant,tape,ready)
    return dict(first_mismatch=first,reproduced=tape['returns'] if first is None else None)


def verify(data, template):
    archives = screen.games()
    earlier = {key:run.History() for key in ROLES}
    games = {key:[] for key in ROLES}
    rows = data['rows']
    expected = [(i,role) for i in range(len(archives)) for role in run.ROLES]
    assert [(r['i'],r['role']) for r in rows]==expected[:len(rows)]
    if data['blocked'] is None:
        assert len(expected)==len(rows)
    else:
        assert tuple(data['blocked'][:2])==expected[len(rows)]
    commands = 0
    swaps = []
    for row in rows:
        i,role = row['i'],row['role']
        if role=='early':
            # Reissue the practical comparator too, without any extra teaching.
            agent = run.make(template,i,earlier['ordinary'],'ordinary')
            original_history = deepcopy(earlier['ordinary'])
            original_gain = original_history.gain
            base = archives[i]
            assert run.reissue(agent,base,data['ready']) is None
            assert agent.requests==base['requests']
            run.retain(earlier['ordinary'],agent)
            games['ordinary'].append(base)
            commands += sum(len(p['obs']) for p in base['points'])
        g = base if row['source']=='ordinary' else data['branches'][row['source']]
        if role=='early' and row['first'] is not None:
            a = earlier['early']
            b = original_history
            swaps.append(dict(i=i, original=original_gain.read(), early=a.gain.read(),
                early_to_original=exchange(template,i,'early',a,original_gain,base,data['ready']),
                original_to_early=exchange(template,i,'ordinary',b,a.gain,g,data['ready'])))
        agent = run.make(template,i,earlier[role],role)
        assert run.reissue(agent,g,data['ready']) is None
        run.retain(earlier[role],agent)
        assert [r['tick'] for r in agent.requests]==[r['tick'] for r in g['requests']]
        if row['source']==f'{i}-{role}':
            assert agent.requests==g['requests']
        candidate = dict(g,requests=agent.requests)
        assert grade.compare(candidate,base)['first']==row['first']
        games[role].append(candidate)
        commands += sum(len(p['obs']) for p in g['points'])
    return games,commands,swaps


def report(games):
    n = min(map(len,games.values()))
    complete = {k:v[:n] for k,v in games.items()}
    checks = {role:audit_learning(complete[role],role) for role in run.ROLES}
    rows = []
    for i,(base,a,b) in enumerate(zip(*(complete[k] for k in ROLES),strict=True)):
        contrasts = {}
        for role,g in [('ordinary',base),('omit',b)]:
            change = grade.compare(a,g)
            if change['first'] is not None:
                j = change['leg']-1
                v = a['requests'][j]['revision']
                other = g['requests'][j]['revision']
                change['use_raw'] = [v.get('decision',{}).get('use',False),
                                     other.get('decision',{}).get('use',False)]
                change['gain'] = [v['gain'],other['gain']]
                assert change['use_raw'][0]!=change['use_raw'][1] or v['gain']!=other['gain']
            contrasts[role] = change
        rows.append(dict(i=i,id=base['points'][0]['card']['id'],vs=contrasts,
                         scores={k:complete[k][i]['returns'] for k in ROLES}))
    aggregate_scores = {k:aggregate(v) for k,v in complete.items()}
    comparisons = {k:grade.summarize([r['vs'][k] for r in rows]) for k in ('ordinary','omit')}
    for role,c in comparisons.items():
        def turns(k):
            return aggregate_scores[k]['motion']['per_second']['encoder_rapid']
        c['passed'] = (c['without_best']>0 and c['direct_gain']>=2 and turns('early')<=turns(role)
                       and not any(r['scores']['early']==0 and r['scores'][role] for r in rows))
    unmatched = {k:[g['returns'] for g in v[n:]] for k,v in games.items() if len(v)>n}
    return dict(n=n,rows=rows,scores=aggregate_scores,comparisons=comparisons,
                checks=checks,unmatched=unmatched)


def main():
    from . import intercept_games as study
    data = run.read(run.PATH)
    assert all(screen.digest(p)==h for p,h in data['pins'].items())
    with study.context():
        games,commands,swaps = verify(data,study.game.player(None,'carry'))
    results = report(games)
    pins = {str(p):screen.digest(p) for p in
            [run.PATH,Path(grade.__file__).resolve().relative_to(Path.cwd())]}
    results.update(exchange=swaps,blocked=data['blocked'],commands=commands,native=list(data['branches']),pins=pins)
    with RESULT.open('x') as f:
        json.dump(results,f,allow_nan=False,indent=2)
        f.write('\n')
    print(results['n'],results['comparisons'],results['blocked'],commands)
    for k,s in results['scores'].items():
        print(k,s['scores'],s['total'],s['median'],s['motion']['per_second']['encoder_rapid'])
    print(run.cpu())


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
