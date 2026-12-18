"""CL523. Verify the native witness, public histories and actual replies."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from . import rolling_mode as job, live_revision_score as review
from .rolling_mode import ROOT,ROLES,ALLOCATION,digest,_read,_write


def audit(games,role):
    counts = Counter()
    sectors,families = Counter(),Counter()
    for g in games:
        for p in g['points']:
            delivered = p['placements']['delivered']
            requested = p['placements']['requested']
            assert len(delivered)==p['offers']
            assert p['closing_count']-p['opening_count']==sum(d['near_landed'] for d in delivered)
            for i in range(1,len(delivered)):
                req = requested[i]
                counts['replies'] += 1
                counts['alternate_index'] += int(req.get('selected_index')!=0)
                sectors[req.get('selected_sector','unknown')] += 1
                families[req.get('family','unknown')] += 1
                for name in ('low','rebound'):
                    if name in req:
                        counts[name+'_tried'] += 1
                        if 'selected' in req[name]:
                            counts[name+'_selected'] += int(bool(req[name]['selected']))
                        if 'reachable' in req[name]:
                            counts[name+'_with_reachable'] += int(req[name]['reachable']>0)
        obs = [x[1] for p in g['points'] for x in p['obs']]
        for r in g['requests']:
            event = r['revision'].get('rebound')
            if event is not None:
                assert role!='rolling'
                t,k = r['tick'],event['tick']
                when,f = job.library.reversal(obs[t:t+k+1])
                assert when==k and f.tolist()==event['forecast']
                counts['revisions'] += 1
                counts['late'] += int(k>=r['clock'])
    return dict(counts=dict(counts),sectors=dict(sectors),families=dict(families))


def report():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),ALLOCATION,ROOT/'sources.json.gz'}
    files.update(Path(m.__file__) for m in (job,review,review.checks,review.checks.audit,
        review.checks.audit.audit,review.checks.earlier,review.checks.audit.timing))
    allocation = _read(ALLOCATION)
    assert all(digest(k)==v for k,v in allocation['pins'].items())
    assert all(digest(k)==v for k,v in _read(ROOT/'sources.json.gz').items())
    stats,series,details = {},{},{}
    cpu = 0.
    for i,role in enumerate(ROLES):
        games,cost = review.verify(ROOT,role,i,files)
        cpu += cost
        assert [g['points'][0]['card'] for g in games]==allocation['deck']['assessment']
        series[role] = games
        s = stats[role] = review.summary(games)
        d = details[role] = audit(games,role)
        d['short'] = review.feedback(games,role)
        assert d['counts']['replies']==s['total']-s['opponent_misses']
        print(role,*(s[k] for k in ('total','median','max','zeros','scores','halves','opponent_misses')),d['counts'])
    contrasts = {k:review.checks.contrast(series['toward'],series[k],False)
                 for k in ROLES if k!='toward'}
    for k,c in contrasts.items():
        print(k,{a:v for a,v in c.items() if a!='rows'})
    new,old = stats['toward'],stats['rolling']
    passed = (new['median']>old['median'] and new['zeros']<=old['zeros'] and
              contrasts['rolling']['without_best']>0 and new['total']>stats['away']['total'])
    learning = min(contrasts['unit']['halves'])>0 and contrasts['unit']['without_best']>0
    print(passed,learning,cpu)
    _write(ROOT/'results.json',dict(stats=stats,details=details,contrasts=contrasts,passed=passed,
        learning=learning,cpu=cpu,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
