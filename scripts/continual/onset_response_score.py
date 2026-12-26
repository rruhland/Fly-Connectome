"""CL1427. Matched historical forecasts, single pass per condition."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import arm_profile as arm, onset_response as model, servo_state, opening_replay
from .cross_axis import STEP

ROOT = Path('artifacts/cl1427_onset_response')
SIM = ROOT.parent / 'cl1420_as_placed' / 'vision' / 'local'


def read_room(path):
    """Activation-relative CL1420 public readings, no evaluator in the learner."""
    with gzip.open(path) as f:
        rows = json.load(f)
    reference = arm.Profile()
    output = []
    assert len(rows) == 9
    for j, r in enumerate(rows):
        assert j == r['offer']
        active = [s for s in r['trace'] if s['started']]
        if not active:
            assert j == 8  # Inactive hold
            continue
        t0 = active[0]['obs']['now']
        q0 = active[0]['encoder']
        u0 = r['prefix']['origin'][1:4]
        tape = [((s['obs']['now']-t0)*1000, np.subtract(s['issued'][1:4], u0),
                 np.subtract(s['encoder'], q0)) for s in active]
        # The archive's coefficients are a check only.
        np.testing.assert_allclose(reference.model.w.reshape(3, 8)[:, :3].sum(1),
                                   r['local_body'], rtol=0., atol=1.e-10)
        reference.follow(tape)
        output.append((str(r['seed']), tape))
    assert len(output) == 8
    return output


def kernel(prior, history, targets, *, freeze=False, **options):
    learner = model.OnsetResponse(prior, **options)
    for _, tape in history:
        learner.replay(tape)
    return np.vstack([learner.replay(tape, learn=not freeze) for _, tape in targets])


def linear(history, targets, *, freeze=False):
    learner = arm.Profile()
    for _, tape in history:
        learner.follow(tape)
    forecasts = []
    for _, tape in targets:
        forecasts.extend(r['prediction'] for r in learner.follow(tape, learn=False))
        if not freeze:
            learner.follow(tape)
    return np.asarray(forecasts)


def baselines(prior, history, targets):
    yield 'onset', kernel(prior, history, targets)
    yield 'no_onset', kernel(prior, history, targets, startup=False)
    yield 'frozen', kernel(prior, history, targets, freeze=True)
    yield 'fresh', kernel(prior, [], targets)
    yield 'zero_mean', kernel(prior, [], targets, zero_mean=True)
    yield 'reset', np.vstack([kernel(prior, [], [target]) for target in targets])
    yield 'linear', linear(history, targets)
    yield 'linear_fresh', linear([], targets)
    yield 'table', linear([], targets, freeze=True)
    body = servo_state.Body(prior)
    predictions = []
    for i, (_, tape) in enumerate(history + targets):
        body.reset()
        p = [body.tick(u, q) for _, u, q in tape]
        if i >= len(history):
            predictions.extend(p[:-1])
    for label in ('adaptive', 'memory'):
        yield label, np.array([row[label] for row in predictions])
    yield 'still', np.zeros((len(predictions), 3))


def summarize(targets, forecasts):
    ids, step, y, previous, held = [], [], [], [], []
    for key, tape in targets:
        u = np.array([r[1] for r in tape[:-1]])
        delta = np.diff([r[2] for r in tape], axis=0)
        y.extend(delta)
        previous.extend(np.vstack([np.zeros(3), delta[:-1]]))
        ids.extend([key]*len(u))
        step.extend(range(len(u)))
        held.extend(~np.any(np.diff(u, axis=0, prepend=np.zeros((1, 3))), axis=1))
    y, previous, ids, step, held = map(np.asarray, (y, previous, ids, step, held))
    eligible = abs(np.rint(previous / STEP)) >= 2
    event = eligible & (previous*y < 0) & (abs(np.rint(y / STEP)) >= 2)
    first, early = ids == ids[0], step < 5
    windows = dict(all=step >= 0, opening=early, later=~early, first=first,
                   first_opening=first & early, held=held, changed=~held)
    out = dict(counts={k:int(w.sum()) for k,w in windows.items()},
               eligible=int(eligible.sum()), events=int(event.sum()), held_events=int(event[held].sum()),
               measured={}, pairs={})
    for label, p in forecasts:
        assert p.shape == y.shape and np.isfinite(p).all()
        e = abs(y - p)
        lift = abs((y - p) @ opening_replay.LEVER)
        called = eligible & (previous*p < 0) & (abs(p) >= 2*STEP)
        scores = out['measured'][label] = dict(
            mae={k:float(e[w].mean()) if w.any() else None for k,w in windows.items()},
            tangent_mm={k:float(lift[w].mean()) if w.any() else None for k,w in windows.items()},
            axes=e.mean(axis=0).tolist(), opening_axes=e[early].mean(axis=0).tolist(),
            hit=int((event & called).sum()), false=int((~event & called).sum()),
            held_hit=int((event & called)[held].sum()), held_false=int((~event & called)[held].sum()))
        for k in ('all', 'opening'):
            w = windows[k]
            scores[k] = {key:float(e[w & (ids==key)].mean()) for key, _ in targets}
    for k in ('all', 'opening'):
        pairs = out['pairs'][k] = {}
        for name, scores in out['measured'].items():
            if name == 'onset':
                continue
            improvements = {key:x-out['measured']['onset'][k][key] for key,x in scores[k].items()}
            best = max(improvements, key=improvements.get)
            pairs[name] = dict(gained=[i for i,d in improvements.items() if d > 1.e-12],
                               lost=[i for i,d in improvements.items() if d < -1.e-12],
                               best=best, omit_best_gain=float(np.mean(
                                   [d for i,d in improvements.items() if i != best])))
    return out


def transfer(prior, history, targets):
    return summarize(targets, (
        ('onset', kernel(prior, history, targets)),
        ('fresh', kernel(prior, [], targets)),
        ('linear', linear(history, targets)),
        ('linear_fresh', linear([], targets))))


def main():
    start = process_time()
    prior = json.loads(arm.PRIOR.read_text())['broad']
    raw = arm.logs.recorded()
    desk = list(arm.logs.read(StringIO(raw)))
    assert [key for key, _ in desk] == [str(i) for i in range(41,59)]
    practice, scored = desk[:10], desk[10:]
    desk_result = summarize(scored, baselines(prior, practice, scored))
    for name, s in desk_result['measured'].items():
        print(name, {k:round(v,5) for k,v in s['mae'].items()}, s['hit'], s['false'], flush=True)
    old = ROOT.parent / 'cl1313_servo_state' / 'results.json'
    reference = json.loads(old.read_text())['results']['desk']['scores']
    for k in ('adaptive', 'memory'):
        assert abs(desk_result['measured'][k]['mae']['all'] - reference[k]['all']['mae']) < 1.e-10
    sources = {Path(__file__), Path(model.__file__), Path(arm.__file__), arm.PRIOR,
               Path(arm.logs.__file__), Path(opening_replay.__file__), Path(servo_state.__file__),
               Path(model.__file__).with_name('cross_axis.py'), Path(model.__file__).with_name('feedback_motion.py'),
               ROOT/'PROTOCOL.md', old}
    rooms = []
    for g in range(4):
        path = SIM / f'part-{g}.json.gz'
        sources.add(path)
        sim = read_room(path)
        rooms.append(dict(within=summarize(sim[4:], baselines(prior, sim[:4], sim[4:])),
                          to_desk=transfer(prior, sim, scored), from_desk=transfer(prior, practice, sim)))
    result = dict(desk=desk_result, rooms=rooms, cpu=process_time()-start,
                  source=arm.logs.SOURCE, digest=sha256(raw.encode()).hexdigest(),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                        for p in sources})
    (ROOT/'results.json').write_text(json.dumps(result, sort_keys=True, allow_nan=False)+'\n')
    print(result['cpu'])


if __name__ == '__main__':
    main()
