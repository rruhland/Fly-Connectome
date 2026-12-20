"""CL651. Compare continuous and reset revisions on an independent roster."""
from pathlib import Path
import sys
from unittest.mock import patch
from time import process_time
from . import available_cue as guard, fresh_motion as job, moving_forecast_score as audit
from .fresh_motion import ROOT,ROLES,ALLOCATION,N,live
from .moving_forecast_score import _read,review,digest


def deferrals(games):
    rows = []
    for i,g in enumerate(games):
        t = 0
        accepted = []
        for p in g['points']:
            waiting = False
            for receipt,x,*_ in p['obs']:
                waiting |= bool(receipt)
                if waiting and guard.eligible('credit',x,True) and x[1]>guard.cam.PLANE:
                    if guard.available('credit',x,True):
                        accepted.append(t)
                        waiting = False
                    else:
                        rows.append(dict(start=i,tick=t))
                t += 1
        assert accepted==[r['tick'] for r in g['requests']]
    return rows


def report():
    start = process_time()
    files = audit.sources(ROOT)|{guard.note,Path(guard.__file__),Path(job.__file__),Path(__file__),ALLOCATION,ROOT/'sources.json.gz'}
    allocation = _read(ALLOCATION)
    assert allocation['seed']==job.SEED
    assert all(digest(k)==v for k,v in allocation['pins'].items())
    assert all(digest(k)==v for k,v in _read(ROOT/'sources.json.gz').items())
    summary,games,details = {},{},{}
    cpu = 0.
    with patch.object(live,'N',N):
        for i,k in enumerate(ROLES):
            games[k],cost = audit.verify(ROOT,k,i,files)
            cpu += cost
            assert [g['points'][0]['card'] for g in games[k]]==allocation['deck']['assessment']
            d = summary[k] = review.checks.statistics(games[k])
            if k!='carry':
                details[k] = audit.audit(games[k],k)
            print(k,d['scores'],d['total'],d['median'],d['zeros'],d['opponent_misses'])
    blocked = {k:deferrals(g) for k,g in games.items()}
    assert [g['returns'] for g in games['carry'][:14]]==[2,4,0,2,1,1,1,3,1,2,4,5,2,1]
    assert [g['history'] for g in games['carry'][:14]]==[12225,26990,31295,41290,49390,54430,
                                     62250,74770,82020,93455,111660,134400,145365,153180]
    print(blocked)
    contrasts = {k:audit.contrast(games,'twice',k) for k in ROLES[1:]}
    assert contrasts['reset']['rows'][0]['change'] is None
    higher = summary['twice']['median']>max(2.5,summary['carry']['median'])
    learning = all(contrasts[k]['passed'] for k in ('reset','static'))
    audit.save(ROOT,files,start,cpu,summary=summary,details=details,contrasts=contrasts,higher=higher,
               deferrals=blocked,architecture=contrasts['carry']['passed'],learning=learning)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()
