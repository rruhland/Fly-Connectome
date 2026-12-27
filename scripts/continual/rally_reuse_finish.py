"""CL1777. Witness a remaining suffix after an independent court timeout."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import rally_reuse_replay as audit
from .rally_reuse_replay import ROOT, cpu, digest, screen, report

PLAN = ROOT/'WITNESS.md'
LOCK = 'f82589638a6eb6435852018fd5d24acc8ebd9cc7cd5d1d4eac75a938522e1db5'
OUT = ROOT/'witness.json'
LIMIT = 165.


def remaining(data, replay):
    assert set(replay['schedule']) == set(data['branches'])
    assert len(replay['schedule']) == len(data['branches'])
    completed = list(replay['proofs'])
    assert completed == replay['schedule'][:len(completed)]
    rest = replay['schedule'][len(completed):]
    assert (rest or [None])[0] == replay.get('blocked')
    return rest


def main():
    assert digest(PLAN) == LOCK
    if OUT.exists():
        raise FileExistsError(OUT)
    initial = json.loads(audit.OUTPUT.read_bytes())
    data, files = report.complete.load()
    for src in (data, initial):
        assert all(digest(p) == h for p, h in src['pins'].items())
    queue = remaining(data, initial)
    pins = screen.pins({PLAN, Path(__file__), audit.OUTPUT, *files})
    output = dict(pins=pins, queue=queue, proofs={}, budget=LIMIT)
    if queue:
        from scripts.experimental import tt1188_switch_witness as witness, tt2260_low_after_high as far
        from . import intercept_games as study, grip_play_replay as verify
        stock = study.game.game.cap.opening
        with (stock.live.base.stand.arena_context(), witness.G.S.C.speed.fast_court(),
              witness.W.court(data['ready']) as (arena, _), patch.object(witness.N, 'S', far),
              witness.N.course(arena), witness.G.S.C.NEAR.local.partner.enabled([])):
            stock.geometry(arena.model, 'stock')
            arena.max_steps = 1000000
            execute = arena.exchange

            def bounded(*args, **kwargs):
                if cpu() > LIMIT-1:
                    raise TimeoutError
                return execute(*args, **kwargs)

            with patch.object(arena, 'exchange', bounded):
                for key in queue:
                    try:
                        proofs = verify.repeat(witness, arena, data['branches'][key])
                    except TimeoutError:
                        break
                    output['proofs'][key] = [{k: p[k] for k in ('steps', 'count', 'contacts', 'events', 'placements')}
                                             for p in proofs]
                    print(key, round(cpu(), 2), flush=True)
    output['remaining'] = queue[len(output['proofs']):]
    output['cpu'] = cpu()
    with OUT.open('x') as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
