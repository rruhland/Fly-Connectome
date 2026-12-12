"""Replay causal optical observations and grade the common incoming ticks."""
from pathlib import Path

import numpy as np

from . import tt1370_practiced_history as source, tt1371_wrist_planes as tracker
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1372_plane_review')
history = source.history


def cases():
    old = _read(history.PUBLIC)
    labels = _read(history.GRADES)
    assert labels['public'] == _hash(history.PUBLIC)
    for i, (game, rows) in enumerate(zip(old['games'], labels['games'], strict=True)):
        yield 'stock', i, game['packets'], rows
    replay = _read(source.PUBLIC)
    assert replay['code'] == _hash(Path(source.__file__))
    for i, game in enumerate(replay['games']):
        path = source.trial.path(i)
        assert game['source'] == _hash(path)
        for record, point in zip(game['points'], _read(path)['points'], strict=True):
            assert record['rgb'] == point['rgb']
            yield 'look', i, record['packets'], point['trace']


def measure(rows, role):
    common = [r for r in rows if all(x is not None for x in r['estimates'].values())]
    return dict(all=history.C.evaluate(rows), common=history.C.evaluate(common))


def run(save=True):
    groups = dict(stock=[], look=[])
    for role, index, packets, labels in cases():
        reader = tracker.Readout()
        rows = []
        for t, label in enumerate(labels):
            cam, sight = (None, None) if t % 2 else history.capture.unpack(packets[t//2])
            stock = label['estimates'][role]
            x = reader.step(t, cam, sight, None if stock is None else np.asarray(stock))
            rows.append(dict(evaluation=label['evaluation'], estimates={role:stock,
                'planes':None if x is None else x.tolist()}))
        groups[role].extend(rows)
        print(role, index, measure(rows, role)['common'])
    result = {k:measure(rows, k) for k, rows in groups.items()}
    print(result)
    if save:
        ROOT.mkdir(exist_ok=True)
        paths = [Path(__file__), Path(tracker.__file__), Path(tracker.prior.__file__),
                 history.C.OPTIC, source.PUBLIC, history.PUBLIC, history.GRADES]
        _write(ROOT/'summary.json', dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f)
            for f in paths}, results=result))
    return result


if __name__ == '__main__':
    run()
