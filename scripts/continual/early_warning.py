"""CL008. Forecast the recorded policy outcome from public movement history."""
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .early_recovery import cue, digest
from .response_screen import read

ROOT = Path('artifacts/cl008_early_warning')
FOLDERS = ('tt2044_live_lift', 'tt2260_low_after_high', 'tt2280_fresh_switch',
           'tt2290_live_relative/relative')
MODES = ('combined', 'camera', 'body', 'frozen', 'cold', 'wins', 'faults', 'frequency', 'commit')


def features(previous, current):
    """Single-bounce approximation from TT1730. Only measured track and joints."""
    x, y, z, vx, vy, vz = current['x']
    dt = (-1.53 - y) / min(-.5, vy)
    tb = (vz + np.sqrt(max(0., vz*vz + 19.62*(z-.78)))) / 9.81
    depth = -(y + vy * max(0., tb))
    if vz < 0 and tb < dt:
        tb = max(0., tb)
        rest = (dt-tb)/.88
        z, vz = .78, .87*(9.81*tb-vz)
    else:
        rest = dt
    projection = [x + vx*dt, z + vz*rest - 4.905*rest**2, vz-9.81*rest, depth]
    q = np.asarray(current['q'])[:5]
    return (np.r_[current['x'], projection],
            np.r_[q, current['ref'][:5]-q, q-previous['q'][:5]])


@dataclass
class Example:
    panel: str
    launch: int
    leg: int
    lead: int
    early: tuple
    commit: tuple
    outcome: bool


def load():
    pins, rows, fingerprints = {}, [], set()
    for folder in FOLDERS:
        root = Path('artifacts') / folder / 'online'
        index = read(root/'fixed.json')
        assert digest(root/'protocol.json') == index['protocol']
        deck = read(root/'protocol.json')['deck']['fingerprints']
        # Exclude reuse of any assigned release including continuation serves.
        assert not fingerprints.intersection(deck.values())
        fingerprints.update(deck.values())
        for i, h in enumerate(index['files']):
            f = root / f'fixed-{i:02}.json.gz'
            assert h == digest(f)
            pins[str(f)] = h
            for p in read(f)['points']:
                outcome_tick = -1
                for j, (w, c) in enumerate(zip(p['windows'], p['credit'], strict=True)):
                    if j:
                        lead = cue(w['pre'])
                        assert outcome_tick <= w['t'] - lead < c['t']
                        assert w['t'] == c['onset']
                        early = features(w['pre'][-lead-1], w['pre'][-lead])
                        onset = features(w['pre'][-1], w['ticks'][0])
                        rows.append(Example(folder[:6], p['card']['id'], j, lead, early, onset, c['legal']))
                    outcome_tick = c['t']
    assert [sum(r.panel == f[:6] for r in rows) for f in FOLDERS] == [36, 25, 18, 18]
    groups = [{r.launch for r in rows if r.panel == f[:6]} for f in FOLDERS]
    assert sum(map(len, groups)) == len(set.union(*groups))
    return pins, rows


class Forecast:
    """Kernel ridge with observation noise one and fixed prior standardization."""
    def __init__(self, calibration, blocks=(0, 1)):
        self.blocks = blocks
        self.scale = [np.maximum(np.std(b, axis=0), 1e-8) for b in zip(*calibration)]
        self.archive = []
        self.values = []
        self.inverse = np.empty((0, 0))

    def key(self, x):
        return np.concatenate([x[j] / (self.scale[j]*np.sqrt(len(x[j])*len(self.blocks)))
                               for j in self.blocks])

    def similarity(self, key):
        if not self.archive:
            return np.empty(0)
        delta = np.asarray(self.archive) - key
        return .25 + np.exp(-.5 * np.sum(delta**2, axis=1))

    def predict(self, x):
        k = self.similarity(self.key(x))
        return float(np.clip(.5 + k @ self.inverse @ np.asarray(self.values), 0., 1.))

    def update(self, x, legal):
        key = self.key(x)
        k = self.similarity(key)
        g = self.inverse @ k
        v = np.r_[g, -1.]
        self.inverse = np.pad(self.inverse, ((0, 1), (0, 1))) + np.outer(v, v) / (2.25 - k @ g)
        self.archive.append(key)
        self.values.append(float(legal) - .5)


def stream(rows):
    prior = [r for r in rows if r.panel in ('tt2044', 'tt2260')]
    models = {name: Forecast([r.commit if name == 'commit' else r.early for r in prior],
                             {'camera': (0,), 'body': (1,)}.get(name, (0, 1)))
              for name in MODES if name != 'frequency'}
    result = []
    successes, total = 1, 2
    for i, row in enumerate(rows):
        training = i < len(prior)
        observations = {name: row.commit if name == 'commit' else row.early for name in models}
        if not training:
            predictions = {name: m.predict(observations[name]) for name, m in models.items()}
            predictions['frequency'] = successes / total
            result.append(dict(panel=row.panel, launch=row.launch, leg=row.leg, lead=row.lead,
                               predictions=predictions, legal=row.outcome))
        successes += row.outcome
        total += 1
        omit = ('cold',) if training else ('frozen', 'faults' if row.outcome else 'wins')
        for name, m in models.items():
            if name not in omit:
                m.update(observations[name], row.outcome)
    return result


def scores(rows):
    truth = np.array([r['legal'] for r in rows], bool)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r['launch']].append(i)
    losses, report = {}, {}
    for name in MODES:
        p = np.array([r['predictions'][name] for r in rows])
        loss = losses[name] = (p-truth)**2
        ranked = p[truth, None] - p[~truth]
        report[name] = dict(brier=float(loss.mean()), rank=float(np.mean((ranked>0)+.5*(ranked==0))),
                            launch_brier=float(np.mean([loss[g].mean() for g in groups.values()])),
                            flagged_loss=int(sum((p < .25) & ~truth)), false_alarm=int(sum((p < .25) & truth)))
    for name in MODES:
        gain = losses[name] - losses['combined']
        report[name]['remaining_sum'] = float(gain.sum() - max(gain[g].sum() for g in groups.values()))
    return report


def run():
    pins, data = load()
    rows = stream(data)
    panels = {key: scores([r for r in rows if r['panel'] == key]) for key in ('tt2280', 'tt2290')}
    pooled = scores(rows)
    best = pooled['combined']['brier']
    prediction = (all(best <= .9*pooled[k]['brier'] for k in ('frequency', 'camera')) and
                  all(p['combined']['rank'] >= .65 and p['combined']['brier'] <
                      min(p[k]['brier'] for k in ('frequency', 'camera')) for p in panels.values()))
    def beats(k):
        return best < pooled[k]['brier'] and pooled[k]['remaining_sum'] > 0
    return dict(pins=pins, prediction=prediction, prior=beats('cold'),
                feedback=all(beats(k) for k in ('frozen', 'wins', 'faults')),
                panels=panels, pooled=pooled, rows=rows)


if __name__ == '__main__':
    result = run()
    (ROOT/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['prediction'], result['prior'], result['feedback'])
    for name, v in result['pooled'].items():
        print(name, v)
