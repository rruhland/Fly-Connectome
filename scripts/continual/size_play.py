"""CL1594. Remove only the simulation's fitted side-radius perturbation."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from . import chroma_speed_render as archive

ROOT = Path('artifacts/cl1594_size_play')
PANELS = ('even', 'locked', 'mixed')


def packed(rows):
    return json.dumps(rows, allow_nan=False, separators=(',', ':')).encode()


def difference(old, new):
    """Lossless recursive substitutions, including complete changes in length."""
    if type(old) is not type(new):
        return [new]
    if isinstance(old, list) and len(old) == len(new):
        return {str(k): delta for k, (a, b) in enumerate(zip(old, new))
                if (delta := difference(a, b))}
    if isinstance(old, dict) and list(old) == list(new):
        return {k: delta for k, a in old.items() if (delta := difference(a, new[k]))}
    return [] if old == new and repr(old) == repr(new) else [new]


def restored(old, diff):
    if not diff:
        return old
    if isinstance(diff, list):
        return diff[0]
    if isinstance(old, list):
        return [restored(a, diff.get(str(i))) for i, a in enumerate(old)]
    return {k: restored(a, diff.get(k)) for k, a in old.items()}


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def baseline(panel, g):
    return ROOT.parent/f'{archive.size.STREAMS[panel]}{g}.json.gz'


def original(panel, g):
    return archive.ROOT/f'{panel}-{g}.json.gz'


def altered(root, panel, g):
    return root/f'{panel}-{g}.json.gz'


def generate(root, panel, g, intervention, files):
    target = altered(root, panel, g)
    if target.exists():
        raise FileExistsError(target)
    raw = original(panel, g)
    source = baseline(panel, g)
    pins = read(raw)['pins']
    for path, value in pins.items():
        assert archive.digest(path) == value
    for path in [root/'PROTOCOL.md', Path(__file__), raw, *files]:
        pins[str(path.resolve().relative_to(Path.cwd()))] = archive.digest(path)
    prior = read(source)
    batch = []
    with (archive.context(panel, g) as run, intervention(),
          patch.object(run.play, 'path', lambda _: target),
          patch.object(run.play.sim.play, 'save', lambda _, data: batch.extend(data))):
        run.play.generate(g)
    new = json.loads(packed(batch))
    assert len(prior) == len(new)
    diff = difference(prior, new)
    assert packed(restored(prior, diff)) == packed(new)
    result = dict(pins=pins, diff=diff, sha256=sha256(packed(new)).hexdigest(), cpu=archive.cpu())
    with target.open('xb') as f:
        f.write(gzip.compress(packed(result), mtime=0))
    print(panel, g, target.stat().st_size, archive.cpu(), flush=True)


@contextmanager
def raw_size():
    from . import sensor_residual
    method = sensor_residual.SensorError.predict

    def uncorrected(self, mode, features, ratio, wrist):
        assert mode == 'local'
        _, probability = method(self, mode, features, ratio, wrist)
        return ratio, probability

    with patch.object(sensor_residual.SensorError, 'predict', uncorrected):
        yield


def main():
    for name in PANELS:
        for g in range(4):
            if not altered(ROOT, name, g).exists():
                generate(ROOT, name, g, raw_size, [])


if __name__ == '__main__':
    main()
