"""CL1582. Replay the unaltered simulator, retaining compact image moments."""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import rise_size as size, chroma_speed as optical

ROOT = Path('artifacts/cl1582_chroma_speed')
cpu = size.view.cpu.cpu
digest = size.view.cpu.digest
PANELS = ('trainA', 'trainB', 'even', 'locked', 'mixed')


@contextmanager
def context(name, g):
    from . import renew_motion, desk_span, settle_credit
    if name in ('trainA', 'trainB'):
        panel = 'cl1420' if name == 'trainA' else 'cl1434'
        with renew_motion.condition(panel, 'vision') as run, run.setup(g):
            yield run
    elif name == 'mixed':
        with settle_credit.setup(g, 'base', []) as run:
            yield run
    else:
        clock = 'uniform' if name == 'even' else 'locked'
        with (desk_span.config('instant'),
              desk_span.job.condition(g, clock, 'instant', []) as run):
            yield run


@contextmanager
def images(output):
    from . import separation, desk_marks
    read = separation.Images.read

    def capture(self, *args, **kwargs):
        if not hasattr(self, '_optical'):
            self._optical = desk_marks.PersistentStreak()
            self._samples = []
            output.append(dict(frames=self._samples, shutter=self.streams[0].sensor.shutter))
        for row, wrist in read(self, *args, **kwargs):
            t, image, ball = row['stamp'], row['image'], row['ball']
            raw = self._optical.locate(t, image)
            if raw is None:
                raw = desk_marks.small_recovery(self._optical, t, image)
            assert (ball is None) == (raw is None)
            if raw:
                assert tuple(ball[:2]) == tuple(raw[:2])
            start = process_time()
            trail = optical.travel(image, ball, self.reference)
            elapsed = process_time()-start
            self._samples.append([t, raw[2] if raw else None, trail, elapsed])
            yield row, wrist

    with patch.object(separation.Images, 'read', capture):
        yield


def project(rows):
    return [dict(seed=r['seed'], detections=r['detections'], contacts=r['contacts'],
                 issued=[t['issued'] for t in r['trace']]) for r in rows]


def render(name, g):
    from . import separation, desk_marks, desk_cameras, sensor_residual, session_play
    from . import renew_motion, desk_span, settle_credit, stopping_play, setup_lesson_play
    target = ROOT/f'{name}-{g}.json.gz'
    if target.exists():
        raise FileExistsError(target)
    source = ROOT.parent/f'{size.STREAMS[name]}{g}.json.gz'
    files = [ROOT/'PROTOCOL.md', Path(__file__), source,
             Path('scripts/continual/renew_motion.cjs'), Path('scripts/continual/stopping_play.cjs'),
             Path('scripts/continual/settle_credit.cjs'), sensor_residual.source.ROOT/'fast.json']
    files += [Path(module.__file__) for module in (
        optical, size, size.view, separation, desk_marks, desk_cameras, sensor_residual, session_play,
        renew_motion, desk_span, settle_credit, stopping_play, setup_lesson_play)]
    pins = {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}
    archive = json.loads(gzip.decompress(source.read_bytes()))
    rerun, recorded = [], []
    with (context(name, g) as run, images(recorded),
          patch.object(run.play, 'path', lambda _: target),
          patch.object(run.play.sim.play, 'save', lambda _, data: rerun.extend(data))):
        run.play.generate(g)
    assert len(archive) == len(rerun) == len(recorded)
    values = json.loads(json.dumps(project(rerun), allow_nan=False))
    for a, b in zip(project(archive), values, strict=True):
        for k in a:
            assert a[k] == b[k], (a['seed'], k)
    for r, d in zip(archive, recorded, strict=True):
        d['seed'] = r['seed']
        stamps = [v['gate']['stamp'] for v in r['detections']]
        assert stamps == [v[0] for v in d['frames']]
    result = dict(rows=recorded, pins=pins, reads=sum(len(r['trace']) for r in archive),
                  contacts=sum(len(r['contacts']) for r in archive), cpu=cpu())
    with target.open('xb') as f:
        f.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    print(name, g, result['reads'], result['contacts'], cpu(), flush=True)


def main():
    for panel in PANELS:
        for g in range(4):
            if not (ROOT/f'{panel}-{g}.json.gz').exists():
                if cpu() > 660:
                    return
                render(panel, g)


if __name__ == '__main__':
    main()
