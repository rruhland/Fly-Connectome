"""CL2091. Compare only the action at the cut. Ignore any downstream credit."""
from collections import Counter
from pathlib import Path
import numpy as np

from . import rally_action91_trial as pilot, rally_reuse_score as motion
from .rally_action91_trial import history, trial, review, ROOT


def key(r):
    s = r['sample']
    return [s['panel'],*s['index']]


def grade(r, role):
    return r['values'][role]['grades'][0]


def compared(rows, now, then):
    saves, losses = [], []
    games = Counter()
    for r in rows:
        dr = int(grade(r,now)['win'])-int(grade(r,then)['win'])
        k = key(r)
        games[tuple(k[:2])] += dr
        if dr:
            (saves if dr>0 else losses).append(k)
    return dict(saved=saves, lost=losses, change=sum(games.values()),
                trimmed=sum(games.values())-max([0,*games.values()]))


def motion_windows(rows, name):
    windows = []
    held, travel = np.zeros(5,dtype=int), np.zeros(5)
    peak = np.zeros(5)
    for r in rows:
        n = min(r['sample']['n'],*(len(v['q']) for v in r['values'].values()))
        for v in r['values'].values():
            g = v['grades'][0]
            if g['hit'] and g['approach'][0] is not None:
                n = min(n,(round(480*g['approach'][0])+7)//8)
        assert n>4
        v = r['values'][name]
        q, u = np.array(v['q'][:n]), np.array(v['tape'][:n-1])
        assert len(q)==len(u)+1
        windows.append(dict(actions=u,obs=[[None,None,k] for k in q]))
        rest = abs(u)<.001
        drift = abs(np.diff(q,axis=0))*rest
        held += rest.sum(0)
        travel += drift.sum(0)
        peak = np.maximum(peak,np.max(drift,axis=0))
    result = motion.motion([dict(points=windows)])
    result['hold'] = dict(ticks=held,travel=travel,peak=peak,mean=float(travel.sum()/max(1,held.sum())))
    return result


def quantiles(values):
    return np.quantile(values,[.1,.5,.9]) if values else None


def pressure(grades):
    eligible = [g for g in grades if g['win']]
    return dict(n=len(eligible), speed=quantiles([g['exit'][3] for g in eligible]),
                lift=quantiles([g['exit'][4] for g in eligible]),
                radius=quantiles([g['exit'][8] for g in eligible]),
                width=quantiles([g['landing'][0] for g in eligible]),
                depth=quantiles([g['landing'][1] for g in eligible]))


def compare(rows):
    result = {}
    for name in rows[0]['values']:
        grades = [grade(r,name) for r in rows]
        gaps = [r['values'][name]['clearance'] for r in rows]
        early = [r for r in rows if r['sample']['index'][1]==0 and r['sample']['index'][2]<=2]
        values = result[name] = dict(n=len(rows),wins=sum(g['win'] for g in grades),
            hits=sum(g['hit'] and g['approach'][0] is not None for g in grades),
            unavailable=sum(g['approach'][0] is None for g in grades),vs_old=compared(rows,name,'archive'),
            early=dict(n=len(early),wins=sum(grade(r,name)['win'] for r in early),
                       vs_old=compared(early,name,'archive')),
            first_five=sum(g['win'] for g in grades[:5]),
            clear=dict(samples=sum(g['samples'] for g in gaps),minimum=min(g['minimum'] for g in gaps),
                       truncated=sum(g['truncated'] for g in gaps),
                       negative=sum(g['negative'] for g in gaps),
                       violations=[key(r) for r,g in zip(rows,gaps,strict=True) if g['negative']]),
            motion=motion_windows(rows,name),pressure=pressure(grades))
        if name=='carry':
            values['vs_frozen'] = compared(rows,name,'frozen')
            values['vs_late'] = compared(rows,name,'late')
    return result


def summary(rows):
    result = {}
    for panel in [*sorted(set(key(r)[0] for r in rows)),'all']:
        cohort = [r for r in rows if panel=='all' or key(r)[0]==panel]
        out = result[panel] = {}
        for b in [*sorted(set(r['sample']['branch'] for r in cohort)),'all']:
            selected = [r for r in cohort if b=='all' or r['sample']['branch']==b]
            out[b] = compare(selected)
            print(panel,b,{k:(v['wins'],len(v['vs_old']['saved']),len(v['vs_old']['lost']),
                              v['clear']['negative'],round(v['motion']['measured']['jerk']))
                           for k,v in out[b].items()})
    return result


def score(source,dest,extra=()):
    files = {source,Path(__file__),Path(pilot.__file__),Path(motion.__file__),*extra}
    data = pilot.old.verify(source)
    assert data['checks']==sum(len(r['values']) for r in data['rows'])
    rows = data['rows']
    report = summary(rows)
    trial.save(dest,files,panels=report,checks=data['checks'])


if __name__=='__main__':
    score(pilot.DEVELOP,ROOT/'scores.json')
