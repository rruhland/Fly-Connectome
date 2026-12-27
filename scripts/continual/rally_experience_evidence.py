"""CL1888. Diagnostic likelihood ratios with a fixed sequence of actions."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import rally_experience as p, rally_experience_cross_score as score
from .rally_reuse_screen import digest, read, pins

PLAN = p.ROOT/'EVIDENCE.md'
LOCK = 'd3a163352fed66f9aa38ad785f35b4025d519f91fbd4c3e8d11106b0b27aa249'
OUT = p.ROOT/'evidence.json'


def log_advantage(curve, distances, won, k):
    likelihood = curve(np.asarray(distances))
    logp = np.log(likelihood if won else 1.-likelihood)
    return np.array([logp[k]-logp[0], logp[k]-logp[3-k]])


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    assert digest(PLAN) == LOCK
    report = json.loads(score.study.REPORT.read_text())
    assert all(digest(f) == h for f, h in report['pins'].items())
    cross = read(score.study.TRIALS)
    assert all(digest(f) == h for f, h in cross['pins'].items())
    first = read(p.TRIALS)
    curve = p.practice(first['rows'])
    records = {}
    for panel in (914, 1102):
        rows = [r for r in cross['rows'] if r['panel'] == panel]
        clean = [r for r in first['rows'] if r['panel'] == panel]
        table = records[panel] = {}
        for level in (*score.study.LEVELS, -1, 1):
            blocks = np.zeros((3, 2))
            if abs(level) == 1:
                key = 'clean_test_'+str(level)
                for r in clean:
                    blocks[r['game']//8] += log_advantage(curve, r['distances'][3],
                                                          r['wins'][0][3], 1 if level < 0 else 2)
            else:
                key = str(level)
                for r in score.stream(rows, level):
                    blocks[r['game']//8] += log_advantage(curve, r['distances'][0],
                         r['wins'][0][0], 1 if r['bias'] < 0 else 2)
            table[key] = dict(blocks=blocks.tolist(), total=blocks.sum(0).tolist())
            print(panel, key, blocks.sum(0).round(2), blocks[:, 0].round(2))
    out = dict(records=records, pins=pins({Path(__file__), PLAN, score.study.REPORT}),
               cpu=process_time())
    with OUT.open('x') as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
