"""CL488. Score fresh complete starts against unchanged movement and unit gain."""
from pathlib import Path
import sys
from . import live_revision_score as review, fresh_revision as fresh
from .fresh_revision import ROOT, ROLES, ALLOCATION, _read, _write, digest


def report():
    files = {Path(__file__),Path(fresh.__file__),Path(review.__file__),Path(fresh.job.__file__),
             ALLOCATION,fresh.job.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (review.checks,review.checks.audit,review.checks.audit.audit,
                 review.checks.earlier,review.checks.audit.timing))
    allocation = _read(ALLOCATION)
    assert all(digest(k)==v for k,v in allocation['pins'].items())
    assert all(digest(k)==v for k,v in _read(ROOT/'sources.json.gz').items())
    games = {}
    cpu = 0.
    for i,role in enumerate(ROLES):
        games[role],cost = review.verify(ROOT,role,i,files)
        cpu += cost
        assert [g['points'][0]['card'] for g in games[role]]==allocation['deck']['assessment']
    stats = {k:review.summary(v) for k,v in games.items()}
    for k,s in stats.items():
        print(k,*(s[f] for f in ('total','median','zeros','max','third','halves','opponent_misses','scores')))
    offers = {k:review.feedback(games[k],k) for k in ('unit','online')}
    original = {k:review.checks.contrast(games[k],games['original'],False) for k in offers}
    unit = review.checks.contrast(games['online'],games['unit'],False)
    prior = _read(fresh.job.ROOT/'results.json')
    for k,c in list(original.items())+[('unit comparison',unit)]:
        print(k,c['delta'],c['without_best'],c['saved'],c['displaced'],sum(r['first'] is not None for r in c['rows']))
    def learned(s,c):
        return s['online']['median']>=s['unit']['median'] and c['without_best']>0
    paired = {k:review.better(stats,original[k],k) and
                  review.better(prior['stats'],prior['original'][k],k) for k in offers}
    learning = learned(stats,unit) and learned(prior['stats'],prior['controls']['unit'])
    print('replicated',paired,'continued learning',learning,cpu)
    _write(ROOT/'results.json',dict(stats=stats,short=offers,original=original,unit=unit,
           replicated=paired,learning=learning,cpu=cpu,
           pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()
