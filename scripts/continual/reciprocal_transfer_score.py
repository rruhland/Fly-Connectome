"""Rebuild actions and updates on the complete public histories of CL1507."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import reciprocal_transfer as study, optical_action_score as audit
from .optical_action_score import earlier


def verify(rows,role):
    # Independent batch estimate, including only readings available before the cue.
    samples = []
    a,b = study.COEFFICIENTS
    for i,row in enumerate(rows):
        want = row['selected']
        if role=='carry':
            weights = 2./3.*(1./3.)**np.arange(len(samples))[::-1]
            np.testing.assert_allclose(want,weights@np.asarray(samples),rtol=0.,atol=2.e-15)
        elif role=='hard':
            assert want==int(row['probability']>.5)
        else:
            assert want==int(role=='alternative')
        row.pop('correct',None)
        if 'ratio' in row:
            assert i+1<len(rows)
            samples.append(np.clip(b*(a-row['ratio'])/((a-b)*row['ratio']),0.,1.))
            row['delta'] = rows[i+1]['selected']-want
    return [float(np.mean([r['selected'] for r in rows if i<=r['game']<j]))
            for i,j in ((0,3),(3,9),(9,12))]


def gates(stats,contrasts):
    s,b = stats['carry'],stats['original']
    def movement(row):
        m = row['motion']
        if not m:
            return None
        return np.array([m['phases'][k]['turns'] for k in ('stroke','recovery')]+[m['speed_jerk_ratio'][1]])
    x,y = movement(s),movement(b)
    return dict(trimmed=all(v['without_best']>0 for v in contrasts.values()),
                transfer=all(s['phases'][1]>stats[k]['phases'][1] for k in ('original','hard')),
                median=s['median']>=b['median'],immediate=s['zeros']<=b['zeros'],
                restored=sum(s['scores'][10:])>=sum(b['scores'][10:]),
                motion=bool(x is not None and y is not None and np.all(x<=1.1*y)))


def main():
    stats,histories,games = {},{},{}
    files = earlier.sources()|{Path(__file__),Path(study.__file__),Path(audit.__file__),study.DECK}
    roster = earlier._read(study.DECK)
    assert all(earlier.digest(p)==h for p,h in roster['pins'].items())
    files.update(map(Path,roster['pins']))
    total = 0.
    for i,role in enumerate(study.ROLES):
        g,cpu = earlier.read(study.ROOT,role,i,files,len(study.LEVELS))
        total += cpu
        games[role] = g
        s = stats[role] = earlier.notes(g,[0]*len(g))
        assert s['ids']==[r['id'] for r in roster['deck']['assessment']]
        s['phases'] = [sum(s['scores'][a:b]) for a,b in ((0,3),(3,9),(9,12))]
        with patch.object(audit.job,'LEVELS',study.LEVELS):
            history = audit.history(g)
        history.pop('agreements')
        history['mean_selection'] = verify(history['rows'],role)
        histories[role] = history
        print(role,s['phases'],s['scores'],s['median'],s['zeros'],history['mean_selection'],history['updates'])
    contrasts,changes = {},{}
    for role in study.ROLES[1:]:
        contrasts[role] = earlier.compare(stats['carry'],stats[role])
        changes[role] = [audit.shared(g,h) for g,h in zip(games['carry'],games[role],strict=True)]
    criteria = gates(stats,contrasts)
    print(contrasts,criteria,flush=True)
    assert not (study.ROOT/'results.json').exists()
    earlier.save(study.ROOT,files,total+process_time(),stats=stats,histories=histories,
                 comparisons=contrasts,first_changes=changes,checks=criteria)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    main()
