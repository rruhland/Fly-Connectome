"""CL540. Verify commands, native outcomes and example arrival order."""
from pathlib import Path
import sys
from . import servo_flow as study, live_revision_score as prior
from .servo_flow import digest, ROOT, ROLES
from .live_revision_score import checks, summary, verify, _write


def report():
    files = {Path(__file__), study.prior.ALLOCATION}
    files.update(Path(m.__file__) for m in (study, prior, checks, checks.earlier,
                 checks.audit, checks.audit.timing, checks.audit.audit))
    games = {'rolling': verify(prior.job.ROOT, 'online', 0, files)[0]}
    cpu = 0.
    initial = None
    for i, role in enumerate(ROLES):
        games[role], cost = verify(ROOT, role, i, files)
        cpu += cost
        seen = 0
        for g in games[role]:
            if role == 'reset':
                seen = 0
            for r in g['requests']:
                if initial is None:
                    initial = r['choice']['examples']
                assert r['choice']['examples'] == initial+seen
                assert r['history'] == r['choice']['n'] == seen
                seen += int(role != 'frozen')
    stats = {k: summary(v) for k, v in games.items()}
    contrasts = {k: checks.contrast(games['online'], v, k in ('reset', 'frozen'))
                 for k, v in games.items() if k != 'online'}
    for k, s in stats.items():
        print(k, *(s[f] for f in ('total','median','zeros','max','halves','policy','scores')))
    for k, c in contrasts.items():
        print(k, c['delta'], c['without_best'], c['saved'], c['displaced'], c['halves'])
    s = stats['online']
    screen = s['total'] >= 69 and s['median'] >= 3 and s['zeros'] <= 4
    learning = (s['median'] > stats['frozen']['median'] and min(contrasts['frozen']['halves']) >= 0
                and all(contrasts[k]['without_best'] > 0 and s['zeros'] <= stats[k]['zeros']
                        for k in ROLES[1:]))
    print(screen, learning, initial, cpu)
    _write(ROOT/'results.json', dict(stats=stats, contrasts=contrasts, examples=initial,
           screen=screen, learning=learning, cpu=cpu,
           pins={str(f.resolve().relative_to(Path.cwd())): digest(f) for f in files}))


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    report()
