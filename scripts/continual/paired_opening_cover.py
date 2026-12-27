"""CL1674, grading only. Exact coverage of robust strikes by the CL1667 choices."""
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np

from .paired_opening_room import ROOT, ref, save, src


def cover(allowed):
    """Minimum number of columns that cover all rows having any allowed choice."""
    if allowed.ndim != 2 or allowed.dtype != bool:
        raise ValueError('Expected a Boolean matrix of drops by choices')
    n, count = allowed.shape
    if n > 63 or not count:
        raise ValueError('Expected at most 63 arrivals and at least one option')
    codes = (1 << np.arange(n)) @ allowed
    mask = int(np.bitwise_or.reduce(codes))
    single = int(allowed.sum(0).argmax())
    by_code = {}
    for j, code in enumerate(codes):
        by_code.setdefault(int(code), j)
    # Discard choices dominated by a superset, independent of the requested cost.
    maximal = []
    for code in sorted(by_code, key=int.bit_count, reverse=True):
        if code and not any(code & other == code for other in maximal):
            maximal.append(code)
    options = [[c for c in maximal if (c >> j) & 1] for j in range(n)]

    @lru_cache(maxsize=None)
    def solve(rest):
        if not rest:
            return ()
        # Every valid cover contains a choice for the most constrained uncovered drop.
        choices = min((o for j, o in enumerate(options) if (rest >> j) & 1), key=len)
        return min(((c, *solve(rest & ~c)) for c in choices), key=len)

    result = [by_code[c] for c in solve(mask)]
    assert np.all(allowed[:, result].any(1) == allowed.any(1))
    return dict(possible=mask.bit_count(), single=single, covers=int(allowed[:, single].sum()),
                minimum=len(result), witness=result)


def score(rows):
    grid = np.asarray([r['grid'] for r in rows])
    floor = grid.min((1, 2))
    goals = dict(pair=2, triple=3, strongest=floor.max((1, 2))[:, None, None])
    out = {}
    for key, target in goals.items():
        allowed = (floor >= target) & (floor > 0)
        out[key] = dict(opening=cover(allowed.any(2)), joint=cover(allowed.reshape(len(rows), -1)))
    return out


def main():
    files = [Path(__file__), ROOT/'COVER.md', ROOT/'room.json.gz']
    raw = json.loads(gzip.decompress(files[-1].read_bytes()))
    assert src.pins(list(map(Path, raw['pins']))) == raw['pins']
    groups = {}
    for panel in ('switch', 'gentle', 'all'):
        for level in (.62, .78, None):
            rows = [r for r in raw['rows'] if (r['panel'] == panel or panel == 'all') and
                    (level is None or r['level'] == level)]
            name = f'{panel}-{level}'
            groups[name] = results = dict(n=len(rows), **score(rows))
            print(name, [[(s['covers'], s['possible'], s['minimum']) for s in results[k].values()]
                         for k in ('pair', 'triple', 'strongest')])
    save(ROOT/'cover.json.gz', dict(groups=groups, cpu=ref.job.cpu(), pins=src.pins(files)))


if __name__ == '__main__':
    main()
