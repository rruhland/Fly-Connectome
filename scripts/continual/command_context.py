"""CL005. Select an online servo model by requested displacement."""
from copy import deepcopy
import json
import numpy as np

from . import response_screen as screen
from .joint_response import Response
from .transfer_confidence import local

ROOT = screen.ROOT / 'cl005_command_context'
CUT = (5.2 / 60) * np.sqrt(.08 * .65)
PANELS = {'tt2280': 'tt2280_fresh_switch', 'tt2290': 'tt2290_live_relative/relative'}


class MotorMemory:
    def __init__(self, prior, mode):
        self.mode = mode
        self.slow = local(Response()) if mode == 'cold' else deepcopy(prior)
        self.fast = local(Response() if mode in ('cold', 'cold_fast') else prior)

    def use_fast(self, step):
        if self.mode == 'frozen':
            return np.zeros(step.shape[:-1], dtype=bool)
        if self.mode == 'global':
            return np.ones(step.shape[:-1], dtype=bool)
        return (np.max(np.abs(step), axis=-1) < CUT) ^ (self.mode == 'reverse')

    def select(self, step):
        return self.fast if self.use_fast(step) else self.slow

    def weights(self, step):
        return np.where(self.use_fast(step)[..., None, None], self.fast.weights, self.slow.weights)


def models(prior):
    return {name: MotorMemory(prior, name) for name in
            ('context', 'cold', 'cold_fast', 'global', 'frozen', 'reverse')}


def probes():
    archive = screen.cases()
    limits = screen.read(screen.ROOT / 'tt2250_wrist_table/game-0.json.gz')['limits']
    sessions, windows = [], {}
    for panel, folder in PANELS.items():
        for slot in range(12):
            trial = screen.read(screen.ROOT / f'{folder}/online/fixed-{slot:02d}.json.gz')
            seq = []
            for p, point in enumerate(trial['points']):
                for leg, window in enumerate(point['windows']):
                    ticks = window['ticks']
                    windows[panel, slot, p, leg] = ticks[0]
                    q, ref = (np.array([r[key][:5] for r in ticks]) for key in ('q', 'ref'))
                    target = screen.targets(q, ref, point['actions'][window['t']:], limits)
                    for i in range(1, len(target)):
                        step = target[i] - ref[i]
                        if max(abs(step)) > .001:
                            seq.append([q[i]-q[i-1], target[i]-q[i], step, q[i+1]-q[i]])
            assert seq
            sessions.append(np.asarray(seq))
    index = {r['prefix']: r for r in screen.read(screen.ROOT / 'tt2303_rapid_cuts/summary.json')['rows']}
    meta = screen.read(screen.ROOT / 'tt2320_public_departures/observations.json')
    seen, paired = set(), []
    for i in range(14, 34):
        launch, q, ref = archive[i]
        if launch in seen:
            continue
        seen.add(launch)
        row = index[meta[i]['prefix']]
        first = windows[row['panel'], row['slot'], row['point'], row['leg']]
        np.testing.assert_allclose(first['q'][:5], q[0, 0], rtol=0, atol=1e-9)
        base = np.tile(first['ref'][:5], (6, 1, 1))
        step = np.diff(np.concatenate((base, ref[:, :3]), axis=1), axis=1)
        paired.append((q[:, 0], ref[:, :3], step, q[1:, 3] - q[0, 3]))
    assert len(paired) == 19
    return sessions, tuple(np.stack(a) for a in zip(*paired))


def revisit(model, data):
    sessions, (q, ref, steps, truth) = data
    errors = []
    for session in sessions:
        velocity, gap, step, delta = session.transpose(1, 0, 2)
        w = model.weights(step)
        errors.append(np.mean(abs(w[..., 0] * velocity + w[..., 1] * gap - delta)))
    velocity = np.zeros_like(q)
    pos = q.copy()
    for i in range(3):
        w = model.weights(steps[:, :, i])
        velocity = w[..., 0] * velocity + w[..., 1] * (ref[:, :, i] - pos)
        pos += velocity
    return dict(table=float(1000*np.mean(errors)),
                paired=float(1000*np.mean(abs(pos[:, 1:] - pos[:, :1] - truth))))


def release(path, prior, data):
    d = screen.read(path)
    q, ref = (np.array([r[i][:5] for r in d['history']]) for i in (1, 2))
    cmd = screen.targets(q, ref, d['trial']['actions'], d['limits'])
    roles = models(prior)
    rows = []
    for i in range(1, len(cmd)):
        step = cmd[i] - ref[i]
        if max(abs(step)) <= .001:
            continue
        inputs = q[i-1], q[i], cmd[i]
        predictions = {k: m.select(step).predict(*inputs)[0] for k, m in roles.items()}
        rows.append(screen.errors(predictions, q[i+1]-q[i]))
        for name, m in roles.items():
            if name != 'frozen':
                m.select(step).observe(*inputs, q[i+1])
        if len(rows) == 60:
            break
    assert len(rows) > 5
    scores = {k: revisit(m, data) for k, m in roles.items()}
    return dict(release=path.name[0], count=len(rows), small=roles['context'].fast.count,
                first=rows[0], early=screen.average(rows[:5]), later=screen.average(rows[5:]),
                **{key: {k: s[key] for k, s in scores.items()} for key in ('table', 'paired')})


def run():
    prior = screen.source()[0]['carry']
    data = probes()
    rows = [release(screen.ROOT / folder / f'{k}-motor.json.gz', prior, data)
            for folder, names in [('tt1970_wrist_chain', 'JKL'), ('tt1972_wrist_stress', 'MNOQ')]
            for k in names]
    means = {key: screen.average([r[key] for r in rows])
             for key in ('first', 'early', 'later', 'table', 'paired')}
    gains = [r['later']['frozen'] - r['later']['context'] for r in rows]
    later = means['later']
    keep = (later['context'] <= .9 * later['frozen'] and sum(gains) > max(gains)
            and later['context'] < later['reverse']
            and all(means[k]['context'] <= 1.05 * means[k]['frozen'] for k in ('paired', 'table')))
    transfer = all(means[k]['context'] < min(means[k]['cold'], means[k]['cold_fast'])
                   for k in ('early', 'later'))
    mem = MotorMemory(prior, 'context')
    use = dict(ordinary=float(mem.use_fast(np.concatenate(data[0])[:, 2]).mean()),
               paired=float(mem.use_fast(data[1][2]).mean()))
    return dict(means=means, retention=keep, transfer=transfer, table_small_fraction=use,
                without_best=(sum(gains)-max(gains))/(len(rows)-1), rows=rows)


if __name__ == '__main__':
    report = run()
    (ROOT / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print({k: v for k, v in report.items() if k != 'rows'})
    print([(r['release'], r['small'], r['count']) for r in report['rows']])
