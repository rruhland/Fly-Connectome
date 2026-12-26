"""CL1427 exploratory test. Match startup exposure by first request only."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import onset_response_score as study
from .onset_response_score import arm, STEP, ROOT


def distance(a, b, steps=1):
    """RMS command difference in encoder counts."""
    x = np.array([t[1] for t in a[:steps]])
    y = np.array([t[1] for t in b[:steps]])
    return float(np.mean(((x-y) / STEP)**2)**.5)


def subset(history, first, *, near):
    if len(history) < 8:
        raise ValueError('Need two separate histories of four activations')
    order = sorted(range(len(history)), key=lambda i: distance(history[i][1], first))
    selected = sorted(order[:4] if near else order[-4:])
    return [(history[i][0], history[i][1][:9]) for i in selected]


def opening(prior, history, tape):
    target = tape[:6]
    actual = np.diff([q for _, _, q in target], axis=0)
    body = study.servo_state.Body(prior)
    rows = {}
    for _, events in [*history, ('target', target)]:
        body.reset()
        p = [body.tick(u, q) for _, u, q in events]
    for label in ('adaptive', 'memory'):
        rows[label] = np.array([r[label] for r in p[:-1]])
    for startup, name in [(True, 'onset'), (False, 'no_onset')]:
        rows[name] = study.kernel(prior, history, [('target', target)], startup=startup)
    return dict(keys=[k for k, _ in history], distance=[distance(t, tape) for _, t in history],
                mae={name:float(abs(pred-actual).mean()) for name, pred in rows.items()})


def main():
    start = process_time()
    raw = arm.logs.recorded()
    desk = list(arm.logs.read(StringIO(raw)))
    prior = json.loads(arm.PRIOR.read_text())['broad']
    rows = []
    for j in range(10, 18):
        history, (key, tape) = desk[:j], desk[j]
        row = dict(id=key, first_counts=(np.asarray(tape[0][1])/STEP).tolist(),
                   nearest_four_commands=min(distance(t, tape, 4) for _, t in history))
        for name in ('near', 'far'):
            selected = subset(history, tape[:1], near=name=='near')
            row[name] = opening(prior, selected, tape)
        rows.append(row)
    def support(history, targets):
        return [min(distance(t, target) for _, t in history) for _, target in targets]
    rooms = []
    for g in range(4):
        room = study.read_room(study.SIM / f'part-{g}.json.gz')
        rooms.append(dict(to_desk=support(room, desk[10:]), from_desk=support(desk[:10], room),
                          first_counts=[(np.asarray(t[0][1])/STEP).tolist() for _, t in room]))
    summary = {}
    for name in ('near', 'far'):
        summary[name] = {k:float(np.mean([r[name]['mae'][k] for r in rows]))
                         for k in rows[0][name]['mae']}
    print(summary)
    primary = ROOT / 'results.json'
    pins = json.loads(primary.read_text())['pins']
    for p in (Path(__file__), ROOT/'SUPPORT.md', primary):
        pins[str(p.resolve().relative_to(Path.cwd()))] = sha256(p.read_bytes()).hexdigest()
    result = dict(rows=rows, rooms=rooms, summary=summary, cpu=process_time()-start,
                  source=arm.logs.SOURCE, digest=sha256(raw.encode()).hexdigest(), pins=pins)
    (ROOT/'support.json').write_text(json.dumps(result, sort_keys=True, allow_nan=False)+'\n')
    print(result['cpu'])


if __name__ == '__main__':
    main()
