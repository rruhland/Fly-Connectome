"""CL1846. Where does exchanging prior gain change the first issued command?"""
from pathlib import Path
import sys
import json
from copy import deepcopy

from . import return_effect_games_score as test
from .return_effect_games_score import game, OUT, BASE, ROOT, read, cpu, pins, replay

RESULT = ROOT / 'exchange.json'


def main():
    from . import intercept_games as study
    files = {Path(__file__), test.RESULT, OUT}
    files.update(map(Path, json.loads(test.RESULT.read_bytes())['pins']))
    data = read(OUT)
    body, weights = game.fit(files)
    base = read(BASE)['games']
    rows = []
    with study.context():
        template = study.game.player(None, 'carry')
        old = None
        stock = deepcopy(template, memo={id(template.player.acquired): template.player.acquired})
        for i, row in enumerate(data['rows']):
            b = base[i]
            a = read(ROOT/f'branch-{i}.json.gz') if row['first'] is not None else b
            stock.begin((-1, 1)[i % 2])
            actor = game.motor(template, old, i, body, weights)
            exchanged = game.motor(template, old, i, body, weights)
            exchanged.player.gain = deepcopy(stock.player.gain)
            trial = deepcopy(stock, memo={id(stock.player.acquired): stock.player.acquired})
            trial.player.gain = deepcopy(actor.player.gain)
            via_gain = replay.reissue(trial, a, data['ready'])
            with_old = replay.reissue(exchanged, b, data['ready'])
            assert replay.reissue(actor, a, data['ready']) is None
            assert replay.reissue(stock, b, data['ready']) is None
            old = actor
            rows.append(dict(i=i, first=row['first'], stock_using_candidate_gain_on_candidate=via_gain,
                             candidate_using_stock_gain_on_stock=with_old))
    with RESULT.open('x') as f:
        json.dump(dict(rows=rows, pins=pins(files), cpu=cpu()), f, indent=2)
        f.write('\n')
    print([tuple(r.values()) for r in rows if r['first'] is not None], cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
