"""CL1795. Replay the archived motor and branch the desk optics passively."""
from contextlib import contextmanager
import gzip
import inspect
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import desk_marks, side_mass, side_mix, side_mix_images as archive
from . import side_realism as test
from .side_mix_images import cpu, host_delivery, study


def fixed_color():
    sources = [archive.ROOT/f'replay-{i}.json' for i in test.CALIBRATION]
    colors = [json.loads(p.read_bytes())['records'][0]['color'] for p in sources]
    return np.median(colors, axis=0).tolist(), sources


def verify_original(reference, memory, exposures):
    for kind, evidence in exposures.items():
        item = reference['evidence'][kind]
        assert evidence['hash'] == item['hash']
        obs = evidence['local']
        assert all(obs[k] == reference[k] for k in ('color', 'radius', 'forecast'))
        assert obs['mark'] == item['answers']['learn']['mark']
        assert obs['area'] == memory['area'] and obs['n'] == memory['n']
    raw = exposures['genuine']['raw']
    if reference['raw'] is not None:
        assert raw and list(raw[:2]) == reference['raw'][:2]
    else:
        assert raw is None


@contextmanager
def capture(original, memory, fixed, results):
    targets = {r['stamp']: (r, m) for r, m in zip(original, memory, strict=True)}

    class Passive(host_delivery.Images):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            stream = self.streams[0]
            original_image = stream.image
            histories = {name: test.History(fixed) for name in test.SCENES}

            def sample_images(stamp, sample):
                actual = original_image(stamp, sample)
                if stamp > max(targets):
                    return actual
                receipt = inspect.getclosurevars(original_image).nonlocals['receipt'][-1]
                assert stamp == receipt[0]
                times = stream.sensor.exposure(stamp + receipt[1])
                np.testing.assert_allclose([min(times), max(times)], receipt[2:], atol=1.e-10)
                angle = inspect.getclosurevars(type(stream).image).nonlocals['records'][0]['angle']
                removed = False
                kinds = []
                if stamp in targets:
                    ref, prior = targets[stamp]
                    removed = ref['removed']
                    kinds = archive.KINDS[1:]
                    mid = sample(float(np.mean(times))).ball
                observations = {name: {} for name in test.SCENES}
                # Always process alternatives before committing the true image.
                for kind in (*kinds, 'genuine'):
                    genuine = kind == 'genuine'
                    scene = sample if genuine else archive.substitute(sample, kind, mid)
                    frames = [scene(float(t)) for t in times]
                    images = test.expose(stream, frames, angle)
                    if genuine:
                        assert np.array_equal(images['original'], actual)
                    for name, history in histories.items():
                        observations[name][kind] = history.read(
                            stamp, images[name], genuine=genuine, removed=removed)
                if stamp in targets:
                    verify_original(ref, prior, observations['original'])
                    results.append(dict(stamp=stamp, truth=ref['truth'], removed=removed,
                                        cameras=observations))
                return actual

            stream.image = sample_images

    with patch.object(host_delivery, 'Images', Passive):
        yield
    assert [r['stamp'] for r in results] == list(targets)


def run(i):
    assert test.digest(test.PLAN) == test.LOCK and i in test.CASES
    start = cpu()
    path = test.ROOT/f'trial-{i}.json'
    assert not path.exists()
    mode = 'prior' if i < 24 else 'select'
    src = study.ROOT/f'{mode}-{i}.json.gz'
    cost = study.ROOT/f'cost-{mode}-{i}.json'
    old = archive.ROOT/f'replay-{i}.json'
    area = side_mass.ROOT/f'areas-{i}.json'
    player, = json.loads(gzip.decompress(src.read_bytes()))
    expected, replay, memory = [json.loads(p.read_bytes()) for p in (cost, old, area)]
    for obj in (expected, replay, memory):
        assert all(test.digest(k) == v for k, v in obj['pins'].items())
    fixed, inputs = fixed_color()
    receipts, log, results, rows = [], [], [], []

    def verify(dst, data):
        assert dst == src
        rows.extend(json.loads(json.dumps(data, allow_nan=False)))

    with (study.config(mode), study.trial.condition(i, mode, receipts, log) as ctx,
          capture(replay['records'], memory['records'], fixed, results),
          patch.object(ctx.play.sim.play, 'save', verify)):
        ctx.play.generate(study.trial.group(i))
    assert rows == [player] and replay['seed'] == player['seed'] == 178401+i
    assert json.loads(json.dumps(log)) == expected['log']
    assert json.loads(json.dumps(receipts)) == expected['receipts']
    files = [src, cost, old, area, *inputs, test.PLAN, Path(__file__),
             *(Path(m.__file__) for m in (test, side_mix, side_mass, archive,
               desk_marks, archive.desk_cameras, study, host_delivery))]
    data = dict(i=i, seed=player['seed'], fixed=fixed, records=results,
                pins=test.pins(files), cpu=cpu()-start)
    with path.open('x') as f:
        f.write(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')
    print(i, round(data['cpu'], 2), flush=True)


if __name__ == '__main__':
    import cv2
    cv2.setNumThreads(1)
    built = [json.loads(p.read_bytes())['cpu'] for p in test.ROOT.glob('trial-*.json')]
    for i in list(map(int, sys.argv[1:])) or test.CASES:
        if (test.ROOT/f'trial-{i}.json').exists():
            continue
        if sum(built) + cpu() > 255:
            raise RuntimeError('Reserve remaining CPU for verification')
        run(i)
    print('Total process CPU', cpu(), flush=True)
