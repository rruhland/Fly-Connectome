"""CL1651. Inspect one-radius overlap without changing any forecast or threshold."""
from hashlib import sha256
import json
from math import dist

from . import gap_identity_score as sim


def count(rows):
    common = [r for r in rows if 'carry' in r['prediction'].get('points',{})]
    out = {}
    for mode in sim.learn.METHODS:
        one = two = 0
        for row in common:
            assert all(row['passes'])
            x,y = row['actual']
            radius = row['radius']
            point = row['prediction']['points'][mode]
            errors = [dist(point,(x+dx*radius,y+dy*radius))/radius for dx,dy in sim.SHIFTS]
            one += int(errors[0] < min(errors[1:5]))
            two += int(errors[0] < min(errors[5:]))
            assert errors[0] > 1 or min(errors[1:5]) <= 1
        out[mode] = [one,two]
    return dict(n=len(common),closer_than_all=out)


def ranks(data):
    return {k:dict(all=count(rows),turn=count([r for r in rows if r['turn']]),
                   hidden_turn=count([r for r in rows if r['hidden_turn']])) for k,rows in data.items()}


if __name__ == '__main__':
    log = sim.ROOT/'events.json.gz'
    values = dict(input_sha256=sha256(log.read_bytes()).hexdigest(),results=ranks(sim.load(log)))
    target = sim.ROOT/'ranks.json'
    if target.exists():
        assert values == json.loads(target.read_bytes())
    else:
        with target.open('x') as f:
            json.dump(values,f,indent=2)
            f.write('\n')
