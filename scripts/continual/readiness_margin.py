"""CL1730. Reconstruct CL1726/1728 changing plants and test release timing."""
import gzip
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from . import adaptive_level as roster, grip_control as other, drop_timing as timing
from . import repeat_cause, sliding_impact as fork, plant_switch_score as score
from .drop_timing import sim

ROOT = Path('artifacts/cl1730_readiness_margin')
MODES = dict(prior=roster, adapt=roster, reverse=roster, grip=other, wrong=other)
JS = Path(__file__).with_suffix('.cjs')


def capture(g, mode):
    # The older film adapter simulated stationary mechanics by restarting
    # each movement. Use the real issued history across both switches.
    before = subprocess.check_output
    parameters = sim.parameters

    def dispatch(args, **kw):
        if args[:3] == ['node', '-r', './scripts/continual/fast_impact.cjs']:
            assert args[3] == sim.base.SCRIPT
            args = ['node', str(JS)]
        return before(args, **kw)

    def response(r, setup, constants, k, group):
        p = parameters(r, setup, constants, k, group)
        a = np.array(roster.curves(group)[int(r['offer'] in (2, 3))])
        if sim.base.play.job.run.alternate(group):
            a = a[[1, 0, 2]]
        p[31:58] = (a*np.array(p[39:58:9])[:, None]).ravel().tolist()
        return p

    with (patch.object(timing, 'play', MODES[mode]), patch.object(sim, 'parameters', response),
          patch.object(subprocess, 'check_output', dispatch)):
        return timing.capture(g, mode)


def judge(simulate, plane, film, expected):
    p = film['params']
    u = np.array(film['tape'])[None]
    limit = (film['stop']+p[107])/30
    h = np.stack([simulate(timing.desynchronize(p, i), u)[0] for i in range(-6, 7)])
    actual = h[6, h[6, :, 3] > 0]
    target = np.array(film['expected']).reshape(-1, 5)
    np.testing.assert_allclose(actual, target, rtol=0, atol=1.e-7)
    n, high = [repeat_cause.counts(h, limit, mm) for mm in (45, 50)]
    assert n[6] == score.count(expected, 45) and high[6] == score.count(expected, 50)
    miss = n[6]+1
    wide = plane(p, u)[0]
    np.testing.assert_array_equal(wide[:miss], h[6, :miss])
    fail = repeat_cause.first_failure(wide[miss], limit)
    assert fail
    return dict(hits=n.tolist(), high=high.tolist(), failure=fail, next=wide[miss].tolist(),
                error=float(abs(actual-target).max(initial=0)), limit=limit)


def main():
    files = [ROOT/'PROTOCOL.md', Path(__file__), JS, sim.CPP, sim.FIT, fork.CONTACT,
             sim.base.SCRIPT, roster.base.JS, *(Path(m.__file__) for m in (
             roster, other, timing, sim, fork, timing.ref, timing.ref.body, sim.base,
             repeat_cause, score, score.audit, score.stop))]
    rows = []
    code = fork.source()
    assert code.count('if(r>.076) return count;') == 1
    with (fork.runtime() as simulate, patch.object(fork, 'source', return_value=code.replace(
            'if(r>.076) return count;', 'if(r>.076 && count==0) return count;')),
          fork.runtime() as plane):
        for g in range(4):
            histories = {}
            all_rows = {}
            for k, run in MODES.items():
                files.extend([run.ROOT/f'cost-{k}-{g}.json', run.path(g, k)])
                all_rows[k] = score.read(run.path(g, k))[:-1]
                histories[k] = capture(g, k)
            for j in range(6):
                masks = [score.audit.interval(r[j]) for r in all_rows.values()]
                common = set.intersection(*map(set, masks))
                seed = all_rows['prior'][j]['seed']
                item = dict(group=g, offer=j, seed=seed, common=len(common))
                for k, h in histories.items():
                    r, film = all_rows[k][j], h[j]
                    assert seed == r['seed'] == film['seed']
                    grade = judge(simulate, plane, film, r)
                    item[k] = dict(grade, motion=score.audit.movement(r, common), film=film)
                rows.append(item)
            print(g, score.past.job.base.cpu(), flush=True)
    data = dict(rows=rows, modes=list(MODES), cpu=score.past.job.base.cpu(),
                pins=repeat_cause.pins(files))
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
