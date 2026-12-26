"""CL1513. Reconstruct and check the two archived sets of physical prefixes."""
from contextlib import nullcontext
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import motion_alternative as previous

ROOT = Path('artifacts/cl1513_paired_lift')
PREFIX = ROOT/'prefix.json'


def pins(files):
    return {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in files}


def capture(job, group, sim, constants, weights):
    ec = sim.base
    check = subprocess.check_output
    output = []

    def dispatch(args, **kwargs):
        if args == ['node', ec.SCRIPT]:
            args = ['node', '-r', './scripts/continual/fast_impact.cjs', ec.SCRIPT]
        return check(args, **kwargs)

    def unchanged(r, _):
        before = r['warm'] + r['idle'] + r['prefix']['prep']
        commands = [t['issued'] for t in r['trace']]
        assert r['trace'][16]['i'] == 1 and not r['trace'][16]['started']
        return (dict(cuts=[dict(cut=16)], n=r),
                dict(commands=commands, origin=r['prefix']['origin'], edits=[dict(cut=16, options=[commands[16:17]])],
                     before=[t['issued'] for t in before]))

    def collect(w, at, _, r):
        trace = r['trace'][16:]
        state = sim.reach.pack(w, r, trace[0], 16)
        assert at == 1 and not state['hits']
        p = np.r_[sim.parameters(r, state, constants, 'online', group), w.spin, w.mu]
        order = [1, 0, 2] if ec.play.job.run.alternate(group) else [0, 1, 2]
        np.testing.assert_allclose(p[31:58], np.array(weights['elbow'])[order].ravel(), atol=1e-11)
        base = np.array([t['issued'] for t in trace])/sim.STEP
        assert (base == np.rint(base)).all()
        actual = np.array([t['measured'] for t in trace])
        err = np.max(np.abs(previous.measured(p, base)[:-1]-actual))
        assert err < 1e-8
        start = next(i for i, t in enumerate(trace) if t['started'])
        stop = next((i for i, t in enumerate(trace) if t['stopped']), len(trace))
        assert start > 1 and stop < len(trace)
        early = None
        falling = False
        for i, t in enumerate(trace[:stop]):
            for mark in t['obs']['samples']:
                if mark:
                    falling |= mark['vz'] < -.28
                    if i >= start and falling and mark['vz'] > .28 and early is None:
                        early = i
        late = previous.history.revisions(trace).get('revision1')
        period = next((i for i, t in enumerate(trace[:stop]) if t['choice'] and
                       t['choice']['period'] is not None), None)
        assert early is None or early+1 > 30*r['contacts'][0]['time']
        output.append(dict(seed=r['seed'], group=group, offer=r['offer'], start=start, stop=stop, early=early,
            late=late, k=period, params=p.tolist(), original=np.array(weights['original'])[order].ravel().tolist(),
            commands=[base.astype(int).tolist()], checks=[sim.values(r['contacts'])], measured_error=err))

    with job.condition(group, 'online') as run:
        rows = json.loads(gzip.decompress(job.path(group, 'online').read_bytes()))[:-1]
        adapter = SimpleNamespace(setup=lambda _: nullcontext(), offers=lambda g: list(run.play.offers(g))[:-1])
        with (patch.multiple(ec, run=adapter, design=unchanged, evaluate=collect),
              patch.object(subprocess, 'check_output', dispatch)):
            ec.build(group, rows, [None]*len(rows))
    assert len(output) == len(rows)
    return output


def main():
    from . import release_learning as job, release_learning_inward as inward, sliding_impact as fork
    sim = fork.sim
    constants = sim.constants()
    weights = json.loads(sim.FIT.read_text())['fits']
    files = [ROOT/'PROTOCOL.md', Path(__file__), sim.CPP, sim.FIT, fork.CONTACT,
             *(Path(x.__file__) for x in (job, inward, previous, sim, fork, sim.base, sim.reach))]
    panels = {}
    with fork.runtime() as test:
        for key, context in [('CL1502', nullcontext()), ('CL1508', inward.inward())]:
            with context:
                rows = []
                for g in range(4):
                    files.append(job.path(g, 'online'))
                    rows.extend(capture(job, g, sim, constants, weights))
                    print(key, g, previous.cpu_time(), flush=True)
                panels[key] = dict(audit=fork.verify(test, rows), rows=rows)
                print(key, panels[key]['audit'], flush=True)
    with PREFIX.open('x') as f:
        json.dump(dict(panels=panels, cpu=previous.cpu_time(), pins=pins(files)), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
