"""CL958. Cross memory from prior drops and current online learning on drop four."""
from contextlib import contextmanager
import json
from math import isclose
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import shaft_transfer as study
from .shaft_transfer import job, trial, prior
from .shaft_learning_score import score

ROOT = Path('artifacts/cl958_steering_history')
ROLES = ('broad', 'locked')


def history(rows):
    xx, xy = study.archive()
    lessons = []
    for r in rows:
        if r['role'] != 'broad' or r['offer'] >= 3:
            continue
        for t in r['trace']:
            l = t['steering']['lesson']
            if l:
                old = xy/xx
                xx += l['position']**2
                xy += l['position']*l['target']
                assert isclose(xy/xx, l['coefficient'], abs_tol=1.e-10)
                lessons.append(dict(seed=r['seed'], tick=t['i'], change=xy/xx-old, before=old,
                                    vy=t['obs']['shaft']['vy'], **l))
    return (xx, xy), lessons


def path(g):
    return study.ROOT/f'part-{g}.json.gz'


@contextmanager
def experiment(g):
    start = study.archive()
    previous, _ = history(job.sim.play.read(path(g)))

    def new(role, origin):
        return study.stream(start if role == 'broad' else previous)(role, origin)

    with patch.multiple(job.room, jobs=lambda group: [list(study.jobs(group))[3]], CAL=study.CAL), \
            patch.multiple(job, ROOT=ROOT, STATE=prior.STATE, ROLES=ROLES, bind=trial.bind), \
            patch.multiple(trial, ROLES=ROLES, Steering=new):
        yield


def verify(g):
    with experiment(g):
        return score.verify(g)


def divergence(a, b):
    i = score.audit.comparison.match(a, b)
    if i is None:
        return None
    t, u = [next(s for s in r['trace'] if s['i'] == i) for r in (a, b)]
    first = next((v['i'] for v in a['trace'] if v['steering']['lesson']), None)
    return dict(tick=i, label=first, early=first is None or i<=first,
                aims=[x['readout']['aim'] if x.get('readout') else None for x in (t, u)],
                view=t['obs']['shaft'], issued=[t['issued'], u['issued']])


def report():
    start = process_time()
    archive = study.ROOT/'results.json'
    files = {Path(__file__), ROOT/'PROTOCOL.md', archive, Path(trial.__file__), Path(study.__file__),
             Path(job.__file__), Path(score.__file__), study.CAL, prior.STATE}
    old = json.loads(archive.read_text())
    digest = score.base.digest
    assert all(digest(k) == v for k, v in old['pins'].items())
    groups, waits, holds, cpu = score.base.collect(ROLES, verify, job.room.ROOMS)
    summary = []
    for g in range(4):
        f = ROOT/f'part-{g}.json.gz'
        files.update((path(g), f, trial.ROOT/f'part-{g}.json.gz'))
        rows = job.sim.play.read(path(g))
        b, d = job.sim.play.read(f)
        a, c = [next(r for r in rows if r['offer']==3 and r['role']==k) for k in ROLES]
        previous, lessons = history(rows)
        assert isclose(previous[1]/previous[0], a['trace'][0]['steering']['coefficient'])
        assert b['trace'][0]['steering']['coefficient'] == c['trace'][0]['steering']['coefficient']
        assert d['trace'][0]['steering']['coefficient'] == a['trace'][0]['steering']['coefficient']
        def active(data, role):
            m, = [r for r in data[role] if r['seed'] == a['seed']]
            return sum(m['active'])
        totals = dict(prior=active(old['groups'], 'locked'), online=active(groups,'broad'),
                      previous=active(groups,'locked'), both=active(old['groups'],'broad'))
        summary.append(dict(seed=a['seed'], totals=totals, initial=previous[1]/previous[0],
                            strongest=max(lessons, key=lambda m:abs(m['change']), default=None),
                            diff=divergence(a,c), current=divergence(a,d), pooled=divergence(b,c)))
    result = dict(groups=groups, holds=holds, summary=summary, cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')
    print([(r['seed'],r['totals']) for r in summary],result['cpu'])


if __name__ == '__main__':
    if sys.argv[1] == 'score':
        report()
    else:
        g = int(sys.argv[1])
        with experiment(g):
            trial.generate(g)
