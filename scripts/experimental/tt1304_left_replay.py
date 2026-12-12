"""Independently replay the complete TT1301 practice tapes and count paid returns."""
from pathlib import Path

from . import tt1188_switch_witness as witness, tt1303_left_windows as windows
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1304_left_replay')
pilot = windows.audit.pilot


def run():
    ROOT.mkdir(exist_ok=True)
    receipt = pilot.ROOT/'prior.json'
    summary = _read(receipt)
    assert summary['protocol'] == _hash(pilot.PLAN)
    ready = _read(witness.G.S.C.NEAR.source.PLAN)['ready']
    points = []
    with (witness.G.S.C.speed.fast_court(), witness.W.court(ready) as (arena, _),
          windows.course(arena)):
        arena.max_steps = 1000000
        for i, h in enumerate(summary['files']):
            f = pilot.ROOT/f'prior-{i:02}.json.gz'
            assert _hash(f) == h
            game = _read(f)
            count = 0
            for j, pt in enumerate(game['points']):
                observed = witness.replay(arena, pt, count)
                count = observed['count']['closing']
                points.append(dict(index=i, point=j, source=h, **observed))
            assert count == game['returns'] and points[-1]['count']['reason'] == 'arm_fault'
            print(i, count, flush=True)
    assert len(summary['files']) == pilot.N
    assert sum(p['stats']['near'] for p in points) == summary['stats']['total']
    refs = [Path(m.__file__) for m in (windows, witness, witness.W)]
    refs.extend([pilot.PLAN, receipt, Path(__file__)])
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in refs}
    _write(ROOT/'summary.json', dict(pins=pins, points=points, steps=sum(p['steps'] for p in points),
           contacts=sum(p['contacts'] for p in points)))


if __name__ == '__main__':
    run()
