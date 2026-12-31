"""CL1974. Practice with equal cue preparations and different reversals."""
from pathlib import Path
import sys
import numpy as np

from . import rally_extension as policy, rally_canopy_live as live
from .rally_extension_court import ROOT, PLAN, store, court, cases, branch, cpu, equivalent, fixed

OUT = ROOT/'brake.json.gz'
STYLES = ('smooth', 'servo', 'reset', 'long')


def select(r, bank):
    record = r['details']['joint']
    if not record['active']:
        return False
    f = np.asarray(record['incoming'][:6])
    x, y = [live.fit.demonstrator(b, f) for b in bank[:2]]
    return bool(y[11] > .03 and x[11] < y[11]+.01)


def summary(r, mode, batch):
    def one(b):
        g = b['grades']
        return 'S' if all(w['win'] for w in g) else 'W' if g[0]['win'] else '+' if g[0]['hit'] else '-'
    return ''.join(one(b) for b in batch.values())


def wrap(actor, packets):
    return lambda k, q, ref: actor.write(k, q, ref, packets[k] if k < len(packets) else None)


def attempt(env, r, p, state, mode, bank, kind=policy.Drive, styles=STYLES):
    old = branch(r, mode)
    t = r['m']['t']
    f = np.array(r['m']['f'])
    controls = np.asarray(old['tape'])
    direction = controls[-47]
    packets = [o[1] for o in p['obs'][t:t+46]]
    actors = {'matched':fixed(controls[-46:])}
    refs = r['details'][mode]['cue']
    history = old['history']
    lookup = {}
    for name in styles:
        item = kind(bank, f, refs, direction, history[-2], env.limits, name)
        lookup[name] = item
        actors[name] = wrap(item, packets)
    batch = env.run(state, actors)
    equivalent(batch['matched'], old)
    for name, actor in lookup.items():
        batch[name].update(goal=actor.goal.tolist(), revision=actor.revision)
        if actor.revision is not None:
            assert all(not g['hit'] or actor.revision < g['approach'][0]*60.
                       for g in batch[name]['grades'][:1])
    return batch


def run(panel, out, files, bank, kind=policy.Drive, styles=STYLES, model=None):
    assert not out.exists()
    rows = []
    files.update({PLAN, Path(__file__), Path(policy.__file__), Path(live.__file__)})
    with court(files) as env:
        for r, p, states in cases(panel, files):
            if not select(r, bank):
                continue
            m = r['m']
            output = {}
            for mode in ('joint', 'wide'):
                source = bank[0] if model is None else model
                output[mode] = attempt(env, r, p, states[mode], mode, source, kind, styles)
            rows.append(dict(m=m, roles=output))
            print(m['i'], m['j'], *(summary(r, label, batch) for label, batch in output.items()), round(cpu(), 2),
                  flush=True)
        store(out, files, rows=rows, checks=env.checks, limits=env.limits.tolist())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    sources = set()
    bank = live.load(sources)[1]
    run(909, OUT, sources, bank)
