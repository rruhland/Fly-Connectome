"""Does the signed score work with ordinary blade proposals on four paired returns?"""
from pathlib import Path
from unittest.mock import patch

from . import tt1341_brush_probe as study
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1342_brush_score')
N = 4


def ordinary(p, windows, target, request):
    return study.brush.switch.proposals(p, windows, target)


def run(a):
    ROOT.mkdir(exist_ok=True)
    tape = study.ROOT/'matched.json.gz'
    report = _read(study.ROOT/'summary.json')
    if report['tape'] != _hash(tape) or report['script'] != _hash(Path(study.__file__)):
        raise ValueError('Changed TT1341 results')
    historical = _read(tape)
    if any(_hash(Path(f)) != h for f, h in historical['pins'].items()):
        raise ValueError('Changed TT1341 inputs')
    _, cases = study.replay.inputs()
    observed, results = {}, {}
    ref = historical['rows']['control'][:N]
    with patch.object(study.brush, 'proposals', ordinary):
        for direction in study.brush.DIRECTIONS:
            rows = study.evaluate(a, cases[:N], ref, direction)
            observed[direction] = rows
            data = dict(control=ref, score=rows, brush=historical['rows'][direction][:N])
            results[direction] = {k:dict(
                answered=sum('table' in r for r in samples),
                requested_axis=[study.component(r, direction) if 'table' in r else None for r in samples],
                after_bounce=[study.component(r, direction, 'table') if 'table' in r else None for r in samples])
                for k, samples in data.items()}
            print(direction, results[direction], flush=True)
    out = ROOT/'score.json.gz'
    _write(out, observed)
    _write(ROOT/'summary.json', dict(script=_hash(Path(__file__)), source=_hash(tape),
                   score=_hash(out), by_direction=results))


if __name__ == '__main__':
    replay = study.replay
    G = replay.G
    ready = _read(G.S.C.NEAR.source.PLAN)['ready']
    with (G.S.C.speed.fast_court(), replay.native.court(ready) as (court, _),
          replay.trial.course(court), G.S.C.NEAR.local.partner.enabled([])):
        run(court)
