"""CL1744. Audit chronological histories, direct saves and later rally changes."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

from . import forecast_competition_native as run
from .forecast_competition_native import motor, ROOT
from .inertial_release_score import judge, full_motion, summary_motion

BRANCHES = ROOT/'branches.json.gz'
RESULT = ROOT/'results.json'
ROLES = ('ordinary', *motor.ROLES)


def compare(a,b):
    """A and B share a launch. Compare the first changed arm offer."""
    def sequence(g,k):
        return [v for p in g['points'] for v in p[k]]
    def offered(g):
        wins = []
        for p in g['points']:
            wins.extend(r['near_landed'] for r in p['placements']['delivered']
                        if r['near_bounce'] is not None)
        assert sum(map(bool,wins))==g['returns']
        return wins
    assert a['points'][0]['card']==b['points'][0]['card']
    u,v = [sequence(g,'actions') for g in (a,b)]
    first = next((i for i,(x,y) in enumerate(zip(u,v)) if x!=y),None)
    delta = a['returns']-b['returns']
    row = dict(first=first, direct=0, delta=delta)
    if first is None:
        assert u==v and not delta
        for k in ('obs','events','placements'):
            assert [p[k] for p in a['points']]==[p[k] for p in b['points']]
    else:
        motor.check_prefix(a,b,first)
        leg = sum(r['tick']<=first for r in a['requests'])-1
        assert leg>=0 and a['requests'][leg]['tick']+4==first
        assert a['requests'][leg]['tick']==b['requests'][leg]['tick']
        wa,wb = [offered(g)[leg] for g in (a,b)]
        row.update(leg=leg+1, direct=int(bool(wa))-int(bool(wb)), won=[wa,wb])
    return row


def summarize(changes):
    deltas = [r['delta'] for r in changes]
    total = sum(deltas)
    return dict(changed=sum(r['first'] is not None for r in changes),
                direct_gain=sum(r['direct']>0 for r in changes),
                direct_loss=sum(r['direct']<0 for r in changes),
                later=total-sum(r['direct'] for r in changes),
                gained=sum(max(0,d) for d in deltas), lost=sum(max(0,-d) for d in deltas),
                longer=sum(d>0 for d in deltas),shorter=sum(d<0 for d in deltas),
                total=total,without_best=total-max(0,max(deltas)))


def optics(agent, errors, fixed):
    """Reconstruct scores from only earlier complete observations in batch."""
    short = []
    missing = labels = 0
    for j,r in enumerate(agent.requests,1):
        rev = r['revision']
        c = rev.get('compare')
        if c is None:
            missing += 1
            continue
        d = np.subtract(c['rolling'],c['raw'])
        hist = np.asarray(errors).reshape(-1,5)
        second = (.8*np.eye(5)+hist.T@hist)/(5+len(hist))
        score = float(d@np.linalg.solve(second,d))
        assert len(hist)==c['n'] and abs(score-c['score'])<1.e-8
        assert c['use']==(rev['length']<=4 and score>motor.CUTOFF)
        record = dict(leg=j,tick=r['tick']+4,n=len(hist),gain=rev['gain'],
                      score=score,use=c['use'],length=rev['length'])
        if rev['length']<=4:
            short.append(record)
        if 'target' in c:
            labels += 1
            raw = np.subtract(c['raw'], c['target'])
            old = np.subtract(c['rolling'], c['target'])
            record.update(rolling_error=float(np.linalg.norm(old)),raw_error=float(np.linalg.norm(raw)))
            if not fixed:
                errors.append(raw)
            assert rev['learned_at']>4
        else:
            missing += 1
    return dict(short=short, labels=labels, missing=missing)


def inspect(data, template):
    archives = run.archive()
    games, audits = {}, {}
    memory = {k:motor.Surprise() for k in run.PANELS}
    samples = {k:[] for k in run.PANELS}
    original = {k:deepcopy(template.player.gain) for k in run.PANELS}
    expected = [(k,i,r) for i in range(24) for k in run.PANELS for r in motor.ROLES]
    records = data['rows']
    assert len(records)==len(expected) or data['blocked'][:3]==list(expected[len(records)])
    commands = 0
    for info,(panel,i,role) in zip(records,expected):
        assert (info['panel'],info['i'],info['role'])==(panel,i,role)
        loc = (panel,i)
        candidates = run.pool(archives,panel,i)
        base = next(iter(candidates.values()))
        if loc not in games:
            games[loc] = dict(ordinary=base)
            audits[loc] = {}
            baseline = motor.actor(template,i,motor.Surprise(True))
            baseline.player.command = type(baseline.player).command.__get__(baseline.player)
            baseline.player.gain = original[panel]
            assert motor.reissue(baseline,base,data['ready']) is None
            commands += sum(len(p['obs']) for p in base['points'])
        key = info['source']
        branch = key in data['branches']
        game = data['branches'][key] if branch else candidates[key]
        prior = memory[panel] if role=='carry' else motor.Surprise(role=='fixed')
        agent = motor.actor(template,i,prior)
        assert motor.reissue(agent,game,data['ready']) is None
        commands += sum(len(p['obs']) for p in game['points'])
        if key==f'{panel}-{i}-{role}':
            assert agent.requests==game['requests']
        assert len(agent.requests)==len(game['requests'])
        assert [r['tick'] for r in agent.requests]==[r['tick'] for r in game['requests']]
        if role=='carry':
            memory[panel] = agent.player.surprise
        errors = samples[panel] if role=='carry' else []
        evidence = optics(agent,errors,role=='fixed')
        games[loc][role] = game
        assert info['first']==compare(game,base)['first']
        audits[loc][role] = dict(evidence,source=key)
    return games,audits,commands


def panel_report(games,audits,panel):
    rows = []
    selected = []
    for (k,i),group in games.items():
        if k!=panel:
            continue
        base = group['ordinary']
        row = dict(i=i,id=base['points'][0]['card']['id'], scores={r:g['returns'] for r,g in group.items()},
                   checks=audits[k,i], vs={r:compare(group['carry'],g) for r,g in group.items() if r!='carry'})
        rows.append(row)
        if len(group)==len(ROLES):
            selected.append((row,group))
    summaries = {}
    for role in ROLES:
        seq = [g[role] for _,g in selected]
        scores = [g['returns'] for g in seq]
        grades = [judge(g) for g in seq]
        evidence = [r['checks'][role] for r,_ in selected] if role!='ordinary' else []
        opportunities = [s for e in evidence for s in e['short']]
        summaries[role] = dict(scores=scores,total=sum(scores),median=float(np.median(scores)),
            first=scores[0],first_six=sum(scores[:6]),zeros=scores.count(0),
            offers=sum(o['offers'] for o in grades), partner_faults=sum(o['partner_faults'] for o in grades),
            fallback=sum(o['fallback'] for o in grades), terminal_contacts=sum(o['contact'] for o in grades),
            terminal=dict(Counter(o['terminal'] for o in grades)),
            short=len(opportunities),raw=sum(r['use'] for r in opportunities),
            missing=sum(e['missing'] for e in evidence), labels=sum(e['labels'] for e in evidence),
            motion=summary_motion([full_motion(g) for g in seq]))
    contrasts = {r:summarize([row['vs'][r] for row,_ in selected]) for r in ('ordinary','reset','fixed')}
    return dict(n=len(selected),summaries=summaries,contrasts=contrasts,rows=rows)


def main():
    from . import intercept_games as study
    data = run.read(BRANCHES)
    assert all(run.digest(path)==h for path,h in data['pins'].items())
    with study.context():
        games,audits,commands = inspect(data,study.game.player(None,'carry'))
    reports = {k:panel_report(games,audits,k) for k in run.PANELS}
    for panel,report in reports.items():
        print(panel,report['n'],report['contrasts'])
        for role,s in report['summaries'].items():
            print(role,{k:v for k,v in s.items() if k!='motion'})
    print('commands',commands,'cpu',run.cpu())
    result = dict(panels=reports,commands=commands,blocked=data['blocked'],native=list(data['branches']),
                  source=run.digest(BRANCHES))
    with RESULT.open('x') as f:
        json.dump(result,f,allow_nan=False,indent=2)
        f.write('\n')


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
