"""CL1763. Check protected rollovers, reissue all writes and score whole games."""
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

from . import proposal_calibration_native as job, track_age_score as tables
from .proposal_calibration_native import ROOT, policy, source, parent, first
from .track_age_score import grade

RESULT = ROOT/'results.json'
REFERENCE = Path('artifacts/cl909_intercept_games')


def state(history):
    fingerprint = sha256()
    for x,y in history.model.samples:
        fingerprint.update(np.r_[x,y].astype('<f8').tobytes())
    return dict(job.signature(history),sample_digest=fingerprint.hexdigest())


def active(template,data,baseline):
    ready = data['ready']
    first_run = job.read(first.PATH)
    legacy_run = job.read(parent.PATH)
    archives = source.games()
    records = data['rows']
    plan = [(i,k) for roles in [policy.ROLES,('unit',)] for i in range(24) for k in roles]
    assert [(r['i'],r['role']) for r in records]==plan[:len(records)]
    if data['blocked'] is not None:
        assert tuple(data['blocked'][:2])==plan[len(records)]
    else:
        assert len(records)==len(plan)
    previous = {k:parent.History() for k in ('ordinary',*policy.ROLES,'unit')}
    games = {k:[] for k in previous}
    games.update(legacy=[],first=[])
    rows = []
    commands = 0
    for entry in records:
        i,key,name = entry['i'],entry['role'],entry['source']
        base = archives[i]
        pool = job.pool(i,base,legacy_run['branches'],first_run['branches'])
        if key=='proposal':
            actor = policy.make(template,i,previous['ordinary'],'ordinary')
            assert parent.reissue(actor,base,ready) is None
            assert base['requests']==actor.requests
            policy.retain(previous['ordinary'],actor,'ordinary')
            games['ordinary'].append(base)
            commands += sum(len(p['obs']) for p in base['points'])
            if i<len(legacy_run['rows'])//2:
                old = legacy_run['rows'][2*i]
                games['legacy'].append(base if old['source']=='ordinary' else pool['legacy'])
            earlier = first_run['rows'][2*i]
            prior = earlier['source']
            games['first'].append(pool[prior] if prior in pool else pool['first-early'])
            assert games['first'][-1]['returns']==baseline['rows'][i]['scores']['early']
        prior = previous[key]
        g = data['branches'][name] if name in data['branches'] else pool[name]
        actor = policy.make(template,i,prior,key)
        assert parent.reissue(actor,g,ready) is None
        commands += sum(len(p['obs']) for p in g['points'])
        if name==f'{i}-{key}':
            assert actor.requests==g['requests']
        assert [r['tick'] for r in actor.requests]==[r['tick'] for r in g['requests']]
        policy.retain(prior,actor,key)
        assert job.signature(prior)==entry['kept']
        decisions = []
        for j,r in enumerate(actor.requests,1):
            v = r['revision']
            if 'decision' in v:
                decisions.append(dict(leg=j,tick=r['tick']+4,age=v['length'],gain=v['gain'],
                                      written=v.get('different_at'),**v['decision']))
        if key=='monitor':
            assert all(d['written'] is None for d in decisions)
        games[key].append(dict(g,requests=actor.requests))
        assert grade.compare(g,base)['first']==entry['first']
        rows.append(dict(i=i,role=key,kept=state(prior),decisions=decisions,
                         optical=sum('later' in r['revision'] for r in actor.requests),
                         lessons=sum('teaching' in r['revision'] for r in actor.requests)))
    return games,rows,commands


def difference(a,b):
    d = grade.compare(a,b)
    if d['first'] is not None:
        j = d['leg']-1
        d['gain'] = [g['requests'][j]['revision']['gain'] for g in (a,b)]
    return d


def summary(games,trace):
    n = min(len(games[k]) for k in policy.ROLES)
    assert n>0
    overlap = min(n,len(games['legacy']))
    roles = ('ordinary',*policy.ROLES,'first')
    stats = {k:tables.aggregate(games[k][:n]) for k in roles}
    legacy = {k:tables.aggregate(games[k][:overlap]) for k in ('ordinary','legacy','proposal')}
    pairs = []
    for i in range(n):
        proposal = games['proposal'][i]
        changes = {k:difference(proposal,games[k][i]) for k in (*roles,'legacy')
                   if k!='proposal' and i<len(games[k])}
        matched = trace[3*i]['kept']==trace[3*i+1]['kept']
        pairs.append(dict(i=i,uid=proposal['points'][0]['card']['id'],matched=matched,vs=changes,
                          scores={k:gs[i]['returns'] for k,gs in games.items() if i<len(gs)}))
    contrasts = {k:grade.summarize([r['vs'][k] for r in pairs if k in r['vs']])
                 for k in pairs[0]['vs']}
    n_unit = len(games['unit'])
    unit = {}
    if n_unit:
        unit = {k:tables.aggregate(games[k][:n_unit]) for k in ('ordinary','proposal','unit')}
        unit['vs_proposal'] = grade.summarize([grade.compare(games['unit'][i],games['proposal'][i])
                                              for i in range(n_unit)])
    counts = {}
    for role in policy.ROLES:
        rows = [r for r in trace if r['role']==role][:n]
        decisions = [d for row in rows for d in row['decisions']]
        gain = policy.scalar.optical.Gain()
        for g in games[role][:n]:
            for request in g['requests']:
                policy.scalar.learn(gain,request)
        retained = rows[-1]['kept']
        counts[role] = dict(retained=retained,weight=(retained['denominator']-1)/(gain.norm-1),
                           short=len(decisions),proposals=sum(d['use'] for d in decisions),
                           executed=sum(d['written'] is not None for d in decisions),
                           optical=sum(r['optical'] for r in rows),lessons=sum(r['lessons'] for r in rows))
    main = contrasts['monitor']
    better = all(contrasts[k]['without_best']>0 for k in ('ordinary','first','monitor'))
    displaced = any(r['scores']['ordinary']>0 and not r['scores']['proposal'] for r in pairs)
    turns = lambda role:stats[role]['motion']['per_second']['encoder_rapid']
    passed = (all(r['matched'] for r in pairs) and better and main['direct_gain']>=2
              and not main['direct_loss'] and not displaced and turns('proposal')<=turns('ordinary'))
    unmatched = {key:[g['returns'] for g in games[key][n:]] for key in roles if len(games[key])>n}
    return dict(n=n,overlap=overlap,unit_n=n_unit,unit=unit,stats=stats,legacy=legacy,
                pairs=pairs,contrasts=contrasts,counts=counts,passed=passed,unmatched=unmatched)


def transfer(template,ready,files):
    result = {}
    for k,p in job.screen.earlier.PANELS.items():
        if k==930:
            continue
        games = job.read(p)['games']
        trials = {}
        for role in policy.ROLES:
            memory = parent.History()
            commands = switches = 0
            for i,g in enumerate(games):
                agent = policy.make(template,i,memory,role)
                assert parent.reissue(agent,g,ready) is None
                policy.retain(memory,agent,role)
                commands += sum(len(p['obs']) for p in g['points'])
                switches += sum(r['revision'].get('decision',{}).get('use',False) for r in agent.requests)
            trials[role] = dict(commands=commands,switches=switches,kept=state(memory))
        result[k] = dict(trials=trials,score=tables.aggregate(games))
    result[909] = {}
    for role,path in [('ordinary','carry/live-3.json.gz'),('unit','unit/live-2.json.gz')]:
        file = REFERENCE/path
        files.add(file)
        memory = parent.History()
        commands = 0
        games = job.read(file)['games']
        for i,g in enumerate(games):
            agent = policy.make(template,i,memory,role)
            assert parent.reissue(agent,g,ready) is None
            policy.retain(memory,agent,role)
            commands += sum(len(p['obs']) for p in g['points'])
        result[909][role] = dict(score=tables.aggregate(games),commands=commands)
    return result


def main():
    from . import intercept_games as study
    data = job.read(job.PATH)
    base = first.ROOT/'results.json'
    baseline = json.loads(base.read_text())
    for record in (data,baseline,json.loads(job.screen.SCREEN.read_text())):
        assert all(source.digest(p)==h for p,h in record['pins'].items())
    files = {job.PATH,base,ROOT/'TRANSFER.md',Path(__file__),Path(tables.__file__),Path(grade.__file__)}
    with study.context():
        template = study.game.player(None,'carry')
        games,trace,commands = active(template,data,baseline)
        scores = summary(games,trace)
        supplemental = transfer(template,data['ready'],files)
    pins = {str(p.resolve().relative_to(Path.cwd())):source.digest(p) for p in sorted(files)}
    scores.update(trace=trace,commands=commands,blocked=data['blocked'],transfer=supplemental,pins=pins)
    with RESULT.open('x') as f:
        json.dump(scores,f,allow_nan=False,indent=2)
        f.write('\n')
    print(commands,scores['n'],scores['unit_n'],scores['blocked'],scores['passed'])
    print(scores['contrasts'],scores['counts'])
    for k,s in scores['stats'].items():
        print(k,s['scores'],s['total'],s['median'],s['motion']['per_second']['encoder_rapid'])
    print(job.cpu())


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
