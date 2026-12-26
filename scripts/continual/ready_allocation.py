"""CL1563. Compare pitch assignment during empty preparation under active feedback."""
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

from . import flight_switch as play

ROOT = Path('artifacts/cl1563_ready_allocation')
SCRIPT = Path(__file__).with_suffix('.cjs')
GROUPS = (1, 2)
MODES = ('carry', 'prior', 'exchange')
PANEL = 'both'


def path(g, mode):
    if mode == 'zero':
        return play.path(g, PANEL, mode)
    return ROOT/f'{mode}-{g}.json.gz'


@contextmanager
def condition(g, mode, frames, contacts):
    with play.condition(g, PANEL, 'zero', frames, contacts) as src:
        episode = src.play.episode

        @contextmanager
        def trial(engine, *args):
            def send(header, sample):
                if header and not header.get('pause'):
                    header = dict(header, reserveMode=mode)
                return engine(header, sample)

            with episode(send, *args) as output:
                yield output

        with patch.multiple(src.play, episode=trial, path=lambda k: path(k, mode), SCRIPT=SCRIPT.stem):
            yield src


def generate():
    files = [Path(__file__), SCRIPT, ROOT/'PROTOCOL.md', play.job.JS,
             play.job.law.response.PRIOR, SCRIPT.with_name('remount_play.cjs'),
             SCRIPT.with_name('ready_span.cjs'), SCRIPT.with_name('execution_memory.cjs')]
    files.extend(Path(v.__file__) for v in (play, play.job, play.job.base, play.job.host,
                                           play.job.camera, play.band, play.baseline, play.law,
                                           play.material, play.sliding_drop, play.sliding_drop.physics))
    costs = []
    cpu = play.job.base.cpu
    for mode in MODES:
        for g in GROUPS:
            if costs and cpu()+max(costs)*1.15 > 270:
                raise RuntimeError('Stop at pilot budget')
            receipt, target = ROOT/f'cost-{mode}-{g}.json', path(g, mode)
            assert not receipt.exists() and not target.exists()
            frames, contacts = [], []
            start = cpu()
            with condition(g, mode, frames, contacts) as src:
                inputs = [src.play.PRIOR, Path(src.play.throw.__file__), Path(src.play.throw.arc.__file__)]
                src.play.generate(g)
            assert len(frames) == len(play.OFFERS) and contacts
            costs.append(cpu()-start)
            pins = play.job.law.source.pins([*files, *inputs, target])
            with receipt.open('x') as f:
                json.dump(dict(frames=frames, contacts=contacts, cpu=cpu(), pins=pins), f, allow_nan=False)
                f.write('\n')
            print(mode, g, len(contacts), cpu(), flush=True)


if __name__ == '__main__':
    generate()
