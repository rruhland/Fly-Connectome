"""Separate the effect of carrying rays from sending extrapolations to the arm."""
from pathlib import Path

import numpy as np

from . import tt1441_retained_play as study
from .tt4_transfer_trial import _read, _write, _hash

review, sensor = study.play.review, study.sensor
audit = review.audit
ROOT = Path('artifacts/tt1442_retained_review')
KEYS = ('planes', 'bridge', 'retained')


def replay(packets, fallback):
    readers = sensor.arc.planes.Readout(), sensor.arc.Readout(), sensor.Readout()
    for t, stock in enumerate(fallback):
        camera, sight = (None, None) if t%2 else review.source.panel.history.capture.unpack(packets[t//2])
        x = None if stock is None else np.array(stock)
        estimates = {}
        for role, reader in zip(KEYS, readers, strict=True):
            y = reader.step(t, camera, sight, x)
            estimates[role] = None if y is None else y.tolist()
        a,b = readers[1:]
        assert len(a.rays) == len(b.rays)
        assert (a.turn is None) == (b.turn is None)
        age = None
        if a.turn is not None:
            assert a.turn[0] == b.turn[0] and a.turn[2] == b.turn[2]
            assert np.array_equal(a.turn[1], b.turn[1])
            age = t - round(a.turn[2]*60)
        expired = age is not None and age/60 > sensor.OUTPUT_LIMIT
        assert estimates['retained'] == (stock if expired else estimates['bridge'])
        yield dict(t=t, age=age, estimates=estimates)


def describe(rows):
    common = [r for r in rows if all(v is not None for v in r['estimates'].values())]
    def diff(a,b):
        return sum(r['estimates'][a] != r['estimates'][b] for r in rows)
    return dict(available={k:audit.optical(k, rows) for k in KEYS},
                common={k:audit.optical(k, common) for k in KEYS},
                history_changes=diff('planes', 'retained'), output_changes=diff('retained','bridge'))


def run(save=True):
    study.checked()
    history = _read(review.ROOT/'incoming.json.gz')
    groups, logs, controls = {}, [], 0
    for prior, (role, i, packets, stock, labels) in zip(history, review.cases(), strict=True):
        rows = list(replay(packets, stock))
        controls += len(rows)
        for row, label in zip(rows, labels, strict=True):
            row['evaluation'] = label['evaluation']
        incoming = list(audit.inputs(dict(trace=rows, events=[])).values())
        assert prior['role'] == role and prior['index'] == i
        for old, current in zip(prior['incoming'], incoming, strict=True):
            assert old['t'] == current['t']
            assert all(old['estimates'][k] == current['estimates'][k] for k in KEYS[:2])
        groups.setdefault(role, []).extend(incoming)
        logs.append(dict(role=role, index=i, incoming=incoming))
    summary = {}
    for role, rows in groups.items():
        withheld = [r for r in rows if r['estimates']['retained'] != r['estimates']['bridge']]
        summary[role] = dict(all=describe(rows), intervention=describe(withheld))
        print(role, summary[role]['all'])
    if save:
        ROOT.mkdir(exist_ok=True)
        _write(ROOT/'incoming.json.gz', logs)
        _write(ROOT/'summary.json', dict(controls=controls, results=summary,
            script=_hash(Path(__file__)), protocol=_hash(study.PLAN),
            incoming=_hash(ROOT/'incoming.json.gz')))
    return summary


if __name__ == '__main__':
    run()
