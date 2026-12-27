"""CL1819. Check native launches in a new court with no policy attached."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from .rally_advance_native import OUT, ROOT, cpu, read, pins, digest

PROOFS = ROOT/'witness.json'


def run(limit):
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from . import intercept_games as study, grip_play_replay as verifier

    data = read(OUT)
    result = ROOT/'results.json'
    summary = json.loads(result.read_bytes())
    files = {Path(__file__), OUT, result, Path(verifier.__file__), Path(w.G.S.C.speed.__file__)}
    files.update(map(Path, data['pins']))
    files.update(ROOT/f'{key}.json.gz' for key in data['branches'])
    assert all(digest(k) == v for k, v in data['pins'].items())
    assert all(digest(ROOT/f'{k}.json.gz') == v for k, v in data['branches'].items())
    # Cover the largest new game and all immediate changes in award first.
    priority = {r['source'] for r in data['rows'] if r['i'] < summary['n']
                and summary['effects'][r['role']]['fixed']['rows'][r['i']]['direct']}
    priority.intersection_update(data['branches'])
    lengths = {row['source']: summary['scores'][row['role']]['scores'][row['i']]
               for row in data['rows'] if row['source'] in data['branches']}
    longest = max(lengths, key=lengths.get)
    priority.add(longest)
    priority.update(k for k, length in lengths.items() if length >= 29)
    order = sorted(data['branches'], key=lambda key: (key not in priority, key != longest))
    proof = dict(pins=pins(files), limit=limit, games={}, order=order, priority=sorted(priority))
    assert not PROOFS.exists()
    stock = study.game.game.cap.opening
    with (stock.live.base.stand.arena_context(), w.G.S.C.speed.fast_court(),
          w.W.court(data['ready']) as (arena, _), patch.object(w.N, 'S', far),
          w.N.course(arena), w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(arena.model, 'stock')
        arena.max_steps = 1000000
        for key in order:
            if key not in priority and cpu() > limit:
                break
            game = read(ROOT/f'{key}.json.gz')
            parts = verifier.repeat(w, arena, game)
            proof['games'][key] = [{k: r[k] for k in ('steps', 'contacts', 'count', 'placements', 'events')}
                                    for r in parts]
            proof['cpu'] = cpu()
            PROOFS.write_text(json.dumps(proof, indent=2, allow_nan=False)+'\n')
            print(key, game['returns'], round(cpu(), 2), flush=True)
    proof['cpu'] = cpu()
    PROOFS.write_text(json.dumps(proof, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run(float(sys.argv[1]))
