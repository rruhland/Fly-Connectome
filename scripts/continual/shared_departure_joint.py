"""CL1666 supplemental min-max over activation timing and simultaneous recoil."""
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np

from . import shared_departure_audit as audit
from .shared_departure_audit import trial, past, fork, pins, cpu_time, ALL, ROOT, SEARCH

JOINT = '0512b348c09bd6f4ddc86d8fe0c8ff7b40b7887bc6ff2c1c0027b3c06c457761'
GENTLE = '7f3efa90288a3046f52dd2269da18f644fac1f30aab48909f977bc75ac4bb8f9'
KICKS = (0., 3., -3.)
CUT = 7


def simulate(read, r, tape, values, kicks=KICKS, timing=True):
    """Return [spin, recoil, lag, start, movement, contact, field]."""
    n = len(tape)
    u = np.concatenate([tape, audit.delay(r, tape)]) if timing else tape
    hits = []
    for v in values:
        for k in kicks:
            for b in (0., .2):
                p = trial.plant(r['params'], b, k)
                p[-4] = v
                hits.append(read(p, u)[:, :3])
    return np.array(hits).reshape(len(values), len(kicks), 2, -1, n, 3, 5)


def grade(h, end):
    return trial.grade(h.reshape(-1, *h.shape[-3:]), end)


def eligible(read, r, u):
    return past.score(read(r['params'], u), r['deadline'])[0] >= r['actual']['n']


def screen(read, r, name, init):
    spins = trial.spins(r, name)
    rng = np.random.default_rng([16661, r['seed']])
    def select(tape):
        keep = tape[eligible(read, r, tape)]
        assert len(keep)
        score = grade(simulate(read, r, keep, spins), r['deadline'])
        return keep[trial.order(score, 8)], float(score.max())
    elite, previous = select(init)
    initial = elite[0].copy()
    for step in range(8):
        u = past.propose(r, rng, elite, r['start'])
        h = simulate(read, r, u, spins, (KICKS[step % 3],))
        ids = trial.order(grade(h, r['deadline']), 9)
        elite, current = select(np.concatenate([elite, u[ids]]))
        assert current >= previous-1.e-12
        previous = current
    return initial, elite[0]


def follow(read, r, chosen, spins):
    """Adapt to known delayed activation, remaining blind to spin and arm."""
    delayed = audit.delay(r, chosen[None])[0]
    assert r['start'] < CUT < r['stop']
    branch = dict(r, tape=delayed)
    # Request the nominal position at the split and the original rates after it.
    request = np.diff(chosen[:, 1:4], axis=0, prepend=chosen[:1, 1:4])
    request[CUT] = chosen[CUT, 1:4]-delayed[CUT-1, 1:4]
    catch = past.project(branch, CUT, request[None])[0]
    rng = np.random.default_rng([16662, r['seed']])
    elite = np.stack([delayed, catch])
    for _ in range(6):
        u = past.propose(branch, rng, elite, CUT)
        h = simulate(read, r, u, spins, timing=False)
        assert np.all(h[..., 0, 3] < (1+CUT)/30) and np.all(h[..., 0, 3] > 0)
        elite = u[trial.order(grade(h, r['deadline']), 9)]
    assert np.array_equal(elite[0][:CUT], delayed[:CUT])
    return np.stack([catch, elite[0]])


def outcome(h, r):
    n, m = trial.contacts(h, r['deadline'])
    vals = np.stack([n, m], axis=-1)
    return dict(full=vals.min((0, 1, 2, 3)).tolist(), ontime=vals[:, :, :, 0].min((0, 1, 2)).tolist(),
                late=vals[:, :, :, -1].min((0, 1, 2)).tolist())


def margins(h, end):
    h = h.reshape(-1, *h.shape[-3:])[:, :, 1:3]
    return dict(minLift=h[..., 0].min(0).tolist(), minRise=h[..., 1].min(0).tolist(),
                maxRadius=h[..., 2].max(0).tolist(), minLead=(end-h[..., 3].max(0)).tolist())


def item(read, verify, r, x, tag):
    init = np.stack([trial.unpack(r, x['pitch'][k]) for k in ALL])
    first, final = screen(read, r, tag, init)
    u = np.stack([init[0], init[ALL.index(tag)], first, final])
    for tape in u:
        past.check(r, r['start'], tape)
    grid, indices = audit.bands(r)
    values = [grid[i] for i in indices[tag+'Grid']]
    anchors = [values.index(x) for x in trial.spins(r, tag)]
    h = simulate(verify, r, u, values)
    num = past.score(verify(r['params'], u), r['deadline'])[0]
    assert num[-1] >= num[0] == r['actual']['n']
    out = dict(seed=r['seed'], tag=tag, e=r['e'], nominal=num.tolist(),
               pitch=trial.pack(r, final), initial=next(k for k, v in zip(ALL, init) if np.array_equal(first, v)),
               anchors=outcome(h[anchors], r), grid=outcome(h, r), margin=margins(h, r['deadline']),
               motion=audit.quality(r, final))
    if tag == 'gentle':
        options = follow(read, r, final, trial.spins(r, tag))
        for tape in options:
            past.check(r, r['start'], tape)
        extra = simulate(verify, r, options, values, timing=False)
        ontime = np.repeat(h[:, :, :, :1, -1:], 2, axis=4)
        assert np.all(extra[..., 0, 3] < (1+CUT)/30)
        result = np.concatenate([ontime, extra], axis=3)
        out.update(shift=[trial.pack(r, a) for a in options], shifted=outcome(result, r),
                   shiftMargins=margins(result, r['deadline']))
    return out


def main():
    files = [ROOT/'JOINT.md', ROOT/'GENTLE.md', SEARCH, Path(__file__), Path(trial.__file__),
             Path(audit.__file__), Path(past.__file__), Path(fork.__file__), fork.CONTACT, fork.sim.CPP]
    assert sha256(files[0].read_bytes()).hexdigest() == JOINT
    assert sha256(files[1].read_bytes()).hexdigest() == GENTLE
    old = json.loads(gzip.decompress(SEARCH.read_bytes()))
    cases = trial.read_cases()
    rows = []
    with fork.runtime() as verify, past.observe() as read:
        for tag in ('gentle', 'near', 'both'):
            for x in old['rows']:
                if tag == 'gentle' and x['e'] != .78:
                    continue
                r = cases[x['seed']]
                result = item(read, verify, r, x, tag)
                rows.append(result)
                print(tag, r['seed'], result['grid']['full'], result.get('shifted', {}).get('full'),
                      round(cpu_time(), 2), flush=True)
    result = dict(rows=rows, pins=pins(files), cpu=cpu_time())
    with (ROOT/'joint.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
