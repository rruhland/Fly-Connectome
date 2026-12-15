"""CL283. Replay chosen outcomes only and compare first responses after a switch."""
from collections import Counter
from pathlib import Path
from time import process_time
import numpy as np
from . import wrist_switch as player,wrist_switch_trials as trial
from .wrist_switch_trials import ROOT,SHIFTS,ORDERS,digest,_read,_write


def sequence(mode,phase,panel,rows,training):
    practice,priors,ids,panels,b,two = training
    current = np.flatnonzero(panels==panel)
    controllers = {k:player.Controller(practice,v,k) for k,v in priors.items()}
    out = []
    for j,idx in enumerate(current):
        slot = (phase+j//2)%3
        row = rows[slot][str(panel)][j]
        assert row['launch']==ids[idx]
        entry = {}
        for role,agent in controllers.items():
            v = (two if role=='two' else b)[idx,slot]
            reader = {'stock':'off','fixed':'off','forget':'forget'}.get(role,'keep')
            decision = row['streams'][mode][reader]
            f = np.array(decision['f'])
            a = agent.choose(v,f,SHIFTS.index(-SHIFTS[slot]) if role=='informed' else None)
            award = decision['award'][a]
            agent.write(v,f,a,award)
            entry[role] = dict(action=a,award=award,stable=decision['stable'][a])
        out.append(dict(launch=row['launch'],panel=panel,i=j,mode=mode,phase=phase,slot=slot,
                change=j>0 and j%2==0,revisit=j>=6,table=trial.surface(mode,j,len(current)),entries=entry))
    return out


def summarize(rows):
    out = {}
    for role in player.ROLES:
        net = Counter()
        first = Counter()
        stats = Counter()
        for r in rows:
            v = r['entries'][role]
            full = r['entries']['online']
            won = bool(v['award'])
            impact = int(bool(full['award']))-int(won)
            net[r['launch']] += impact
            if r['change']:
                first[r['launch']] += impact
            stats.update(legal=int(won),stable=int(v['stable']),initial=int(won and r['i']==0),
                         first=int(won and r['change']),five=int(won and r['i']<5),revisit=int(won and r['revisit']),
                         neutral=int(won and not r['slot'] and r['table']=='regular'),
                         different=int(full['action']!=v['action']),saved=int(impact>0),lost=int(impact<0))
        out[role] = dict(stats,margin=sum(net.values())-max([0,*net.values()]),
                        first_margin=sum(first.values())-max([0,*first.values()]))
    return dict(n=len(rows),changes=sum(r['change'] for r in rows),revisits=sum(r['revisit'] for r in rows),
                neutral=sum(not r['slot'] and r['table']=='regular' for r in rows),scores=out)


def report():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(player.__file__),Path(trial.__file__)}
    training = player.train(files)
    rows = []
    branches = cpu = 0
    margins = []
    for i in range(3):
        path = ROOT/f'slot-{i}.json'
        files.add(path)
        data = _read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        branches += data['branches']
        cpu += data['cpu']
        margins.append(data['margin'])
        rows.append(data['rows'])
    games = [r for panel in range(3) for mode in ORDERS for phase in range(3)
             for r in sequence(mode,phase,panel,rows,training)]
    mixed = [r for r in games if r['mode'] in ORDERS[:2]]
    groups = [summarize([r for r in mixed if r['panel']==i]) for i in range(3)]
    combined = summarize(mixed)
    fixed = {m:summarize([r for r in games if r['mode']==m]) for m in ORDERS[2:]}
    passed = all(g['scores']['online'][k]>g['scores'][role][k] for g in groups
                 for k in ('legal','first') for role in ('plain','unprepared'))
    passed &= all(combined['scores'][r][k]>0 for r in ('plain','unprepared') for k in ('margin','first_margin'))
    return dict(groups=groups,combined=combined,fixed=fixed,passed=passed,branches=branches,margin=min(margins),
                cpu=cpu,score_cpu=process_time()-start,records=games,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['passed'],d['branches'],d['margin'],d['cpu'],d['score_cpu'])
    for k in player.ROLES:
        s = d['combined']['scores'][k]
        print(k,[(g['scores'][k]['legal'],g['scores'][k]['first']) for g in d['groups']],
              list(s.values()),[g['scores'][k]['legal'] for g in d['fixed'].values()])
