"""Recount fresh games and isolate the choices affected by prior feedback."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)

import numpy as np
from . import tt2280_fresh_switch as study
from .tt4_transfer_trial import _read,_write

J,F,ROOT = study.J,study.F,study.ROOT


def feedback(games,mode):
    with np.load(F.BANK) as bank:
        roles = {k:study.Credit(bank['x'],bank['y'],mode) for k in ('both','wins','losses','none')}
    changes = []
    counts = [0,0]
    for i,g in enumerate(games):
        for j,p in enumerate(g['points']):
            for k,c in enumerate(p['credit']):
                e = c['eligibility'] or {}
                if 'estimate' not in e:
                    continue
                q = np.array(e['estimate'])
                choices = {r:actor.choose(q)[0] for r,actor in roles.items()}
                a,y = e['program'],c['legal']
                assert choices['both']==a
                if len(set(choices.values()))>1:
                    changes.append(dict(i=i,j=j,k=k,launch=p['card']['id'],before=counts.copy(),
                                        choices=choices,legal=y))
                counts[int(y)] += 1
                for label in ('both','wins' if y else 'losses'):
                    roles[label].feedback(q,a,y)
    return dict(counts=counts,changes=changes)


def report():
    files = [Path(__file__),Path(study.__file__),Path(J.__file__),ROOT/'sources.json.gz']
    games,panels,ablation = {},{},{}
    online = _read(ROOT/'online/protocol.json')
    for role in study.ROLES:
        p = _read(ROOT/role/'protocol.json')
        assert p['deck']==online['deck'] and p['start']==online['start'] and p['mode']==role
        games[role],panels[role],paths = J.panel(role,ROOT)
        files.extend(paths)
        if role in ('online','cold'):
            ablation[role] = feedback(games[role],role)
    paired = {r:J.A.A.J.differences(games['online'],games[r]) for r in study.ROLES[1:]}
    net = {r:sum(x['net'] for x in changes if x['actions'][0]!=x['actions'][1])
           for r,changes in paired.items()}
    summary = {r:v['summary']['stats'] for r,v in panels.items()}
    a,b = summary['online'],summary['prior']
    passed = (net['prior']>=2 and net['frozen']>0 and net['cold']>0 and
              all(a['total']>summary[k]['total'] for k in paired) and
              a['median']>=b['median'] and a['zeros']<=b['zeros'])
    return dict(pins=F.W.T.G.B.A.pins(files),panels=panels,paired=paired,net=net,
                feedback=ablation,learning=passed,partner=panels['online']['passed'])


if __name__=='__main__':
    s = report()
    _write(ROOT/'summary.json',s)
    for k,p in s['panels'].items():
        print(k,p['summary']['stats'],p['summary']['rate'],p['groups']['large_drop'])
    print(s['net'],s['learning'],s['partner'])
