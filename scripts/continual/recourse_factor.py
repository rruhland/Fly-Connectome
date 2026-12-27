"""CL1670. Separate the response prior used to choose effort from motor adaptation."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from . import motor_recourse_screen as screen, shared_departure as arm
from .motor_recourse_screen import study, run, motor, law, fork
from .delayed_reach import pins, cpu_time

ROOT = Path('artifacts/cl1670_recourse_factor')
LOCK = '9ff78665b80dcd18c9e1cfbaf243676372166fe9a9700811b33a4e683acb0e07'
RESPONSES = [(0., 0.), (.2, 0.), (0., 3.), (0., -3.), (.2, 3.), (.2, -3.)]
LABELS = ('flex', 'fixedChoice', 'fixedExecution', 'fixed', 'reset')
STEP = 360./4096


def body(m):
    return m[:24].reshape(3, 8)[:, :3].sum(1)


def masks(n, k, sweep=False):
    """Least-significant three bits freeze shoulder, elbow, wrist before revision."""
    col = np.arange(3)[None, :]+3*(np.arange(n)[:, None] >= k)
    bits = (np.arange(64)[:, None, None] >> col) % 2
    if sweep:
        prefix = np.arange(n)[None, :, None] < np.arange(n+1)[:, None, None]
        bits = np.concatenate([bits, np.broadcast_to(prefix, (n+1, n, 3))])
    return bits.astype(bool)


def intervene(x, frozen, which):
    """Remove the direct response term only. Prediction errors are still learned."""
    a = np.broadcast_to(x, (len(which), *x.shape)).copy()
    delta = a[:, :, 3::11]*np.clip((frozen-.45)/.32, -1.5, 1.5)
    a[:, :, 2::11] += which*delta
    a[:, :, 3::11] *= ~which
    return a


def prequential(e, u, q, m, fixed):
    """Compare on identical commanded increments before observing each next label."""
    w = m[:24].copy()
    cov = m[24:].reshape(24, 24).copy()
    frozen = fixed[:24].reshape(3, 8)
    taps = np.zeros((3, 8))
    out = []
    for i in range(e['r']['start'], e['stop']):
        if out:
            v = q[i, 6:]-q[i-1, 6:]
            d = v-(w.reshape(3, 8)*taps).sum(1)
            d0 = v-(frozen*taps).sum(1)
            errors = np.stack([d, d0])/STEP
            for j in range(3):
                a = cov[:, 8*j:8*j+8] @ taps[j]
                k = a/(1.+a[8*j:8*j+8]@taps[j])
                w += k*(v[j]-w[8*j:8*j+8] @ taps[j])
                cov -= np.outer(k, a)
        else:
            errors = np.zeros((2, 3))
        out.append(errors)
        np.testing.assert_allclose(body(w), q[i, 3:6], atol=1.e-9, rtol=0)
        taps[:, 1:] = taps[:, :-1].copy()
        taps[:, 0] = (u[i, 1:4]-u[i-1, 1:4])*STEP
    return np.array(out)[1:]


def issue(play, e, fit, p, state, detail):
    base = run.start(1)[0]
    choose = lambda m: screen.choose(fit, *study.cues(e, body(m)), 'flex')
    pairs = [choose(state), choose(base)]
    a, b = np.array(pairs).T
    x = study.rates(e, fit['early'][a], fit['late'][b])
    n = len(e['frames'])
    k = e['cut']-e['r']['start'] if n else 0
    which = masks(n, k, detail and e['r']['seed'] == 165219)
    batch = np.concatenate([x, intervene(x[0], body(base), which)])
    states = np.repeat(state[None], len(batch), axis=0)
    flex, q = play(p, e, batch, states, detail=True)
    other = np.repeat(base[None], 2, axis=0)
    fixed, w = play(p, e, x, other, learning='fixed', detail=True)
    reset, _ = play(p, e, x[1:], base[None].copy())
    u = np.concatenate([flex[:2], fixed, reset, flex[2:]])
    assert np.array_equal(u[0], u[len(LABELS)])
    motor.check_commands(e, u)
    before = state.copy()
    state[:] = states[0]
    extra = {}
    if detail and n:
        errors = prequential(e, u[0], q[0], before, base)
        extra = dict(errors=errors.tolist(), active=n, k=k,
                     pitch=u[:5, e['r']['start']:e['stop'], 1:4].astype(int).tolist(),
                     observer=q[0, e['r']['start']:e['stop'], 3:6].tolist(), prior=body(base).tolist())
    return pairs, u, extra


def evaluate(play, sim, fit, e, memory, response, ref):
    seed = e['r']['seed']
    p = arm.plant(e['p'][0], *RESPONSES[response])
    pairs, u, extra = issue(play, e, fit, p, memory, response == 0)
    def test(delta):
        z = p.copy()
        z[-4] += delta
        return sim(z, u, e['setup'])
    def grade(h, mm=45):
        return run.fit.prev.count(h, e['deadline'], mm)
    raw = test(0)
    scores = grade(raw)
    if not response:
        assert [list(a) for a in pairs] == [ref['choices'][j] for j in (1, 6)]
        for j, i in [(0, 1), (3, 6), (4, 5)]:
            for name, mm in [('lo', 40), ('hits', 45), ('hi', 50)]:
                assert grade(raw, mm)[j] == ref[name][i]
            np.testing.assert_allclose(raw[j, 1:3, :4], ref['lifts'][i], atol=1.e-9, rtol=0)
    output = dict(pairs=pairs, scores=scores.tolist(), low=grade(raw, 40).tolist(), high=grade(raw, 50).tolist(),
                  down=grade(test(-1)).tolist(), up=grade(test(1)).tolist())
    if not response:
        output.update(lifts=raw[:, :4, :5].tolist(), **extra)
    return output


def main():
    plan = ROOT/'PROTOCOL.md'
    archive = study.ROOT/'screen.json'
    assert sha256(plan.read_bytes()).hexdigest() == LOCK
    files = [plan, archive, Path(__file__), Path(arm.__file__), Path(study.__file__), Path(motor.__file__),
             Path(screen.__file__), *run.sources()]
    fit = screen.model(files)
    lookup = {r['seed']: r for r in json.loads(archive.read_bytes())['rows'] if r['panel'] == 'switch'}
    rows = []
    with run.runtime() as play, law.runtime(fork) as sim:
        for group in screen.switch(files):
            states = run.start(len(RESPONSES))
            for e in group:
                r = e['r']
                outputs = [evaluate(play, sim, fit, e, states[i], i, lookup[r['seed']])
                           for i in range(len(RESPONSES))]
                rows.append(dict(seed=r['seed'], group=r['group'], offer=r['offer'], start=r['start'],
                                 stop=e['stop'], deadline=e['deadline'], arms=outputs))
                print(r['seed'], outputs[0]['scores'][:5], outputs[0]['scores'][68], round(cpu_time(), 2), flush=True)
    records = dict(rows=rows, responses=RESPONSES, labels=LABELS, pins=pins(files), cpu=cpu_time())
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(records, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
