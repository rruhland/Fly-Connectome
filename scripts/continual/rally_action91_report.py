"""CL2091. Local legal outcomes, shifted-cut stress and exact public prefixes."""
from pathlib import Path
import json
import numpy as np

from . import rally_action91_transfer as later, rally_action91_score as metrics
from .rally_action91_transfer import ROOT,review,first,trial
from .rally_action91_score import compared, key, grade

SUMMARY = ROOT/'summary.json'


def effects(rows,name,other):
    def stable(r,role):
        return all(g['win'] for g in r['values'][role]['grades'])
    def saved(name,other):
        return [key(r) for r in rows if stable(r,name) and not stable(r,other)]
    wins = compared(rows,name,other)
    changed = sum(np.max(abs(np.subtract(r['values'][name]['tape'][:r['sample']['n']],
                                        r['values'][other]['tape'][:r['sample']['n']])))>1e-10 for r in rows)
    return dict(nominal=wins,changed=changed,
                stable=dict(saved=saved(name,other),lost=saved(other,name)))


def summarize(rows):
    early = [r for r in rows if key(r)[2]==0 and key(r)[3]<=2]
    result = {}
    for name in rows[0]['values']:
        grades = [grade(r,name) for r in rows]
        gaps = [r['values'][name]['clearance'] for r in rows]
        detail = result[name] = dict(n=len(rows),wins=sum(g['win'] for g in grades),
            stable=sum(all(g['win'] for g in r['values'][name]['grades']) for r in rows),
            hits=sum(g['hit'] and g['approach'][0] is not None for g in grades),
            unavailable=sum(g['approach'][0] is None for g in grades),
            vs_old=effects(rows,name,'archive'),
            early=dict(n=len(early),wins=sum(grade(r,name)['win'] for r in early),
                       vs_old=compared(early,name,'archive')),
            first_five=sum(g['win'] for g in grades[:5]),
            clear=dict(samples=sum(g['samples'] for g in gaps),minimum=min(g['minimum'] for g in gaps),
                       truncated=sum(g['truncated'] for g in gaps),
                       negative=sum(g['negative'] for g in gaps),
                       violations=[key(r) for r,g in zip(rows,gaps,strict=True) if g['negative']]),
            motion=metrics.motion_windows(rows,name),pressure=metrics.pressure(grades))
        if name=='carry':
            detail['vs_frozen'] = effects(rows,name,'frozen')
            detail['vs_reset'] = effects(rows,name,'reset')
    return result


def distinct(rows,census):
    code = {(s['role'],*s['index']):s['prefix'] for s in census if s['branch']=='wide'}
    assert len(rows)==len(code)
    first_by_prefix = {}
    for r in rows:
        first_by_prefix.setdefault(code.pop(tuple(key(r))),r)
    assert not code
    return list(first_by_prefix.values())


def main():
    files = {later.OUTPUT,Path(__file__),Path(later.__file__),Path(metrics.__file__),
             Path(metrics.motion.__file__), review.AUDIT}
    data = first.old.verify(later.OUTPUT)
    census = json.loads(review.AUDIT.read_bytes())['field']
    rows = data['rows']
    assert data['checks']==len(rows)*12
    history = {role:[r for r in rows if key(r)[0]==role] for role in review.ROLES}
    history.update(all=rows,distinct=distinct(rows,census))
    panels = {name:summarize(r) for name,r in history.items()}
    for k,out in panels.items():
        print(k,{role:(v['n'],v['wins'],len(v['vs_old']['nominal']['saved']),
                       len(v['vs_old']['nominal']['lost']),v['stable'],v['early']['wins'],
                       v['clear']['negative'],round(v['motion']['measured']['jerk']))
                       for role,v in out.items()})
    trial.save(SUMMARY,files,panels=panels,checks=data['checks'])


if __name__=='__main__':
    main()
