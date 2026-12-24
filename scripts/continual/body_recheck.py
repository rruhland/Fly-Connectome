"""CL952. Use both table phases, preserving the CL864 evaluator and controls."""
from pathlib import Path
import json
import sys
from unittest.mock import patch

from . import body_diversity as original, body_diversity_score as score, table_receipts

ROOT = Path('artifacts/cl952_body_recheck')
STATE = ROOT/'priors.json'
AUDIT = table_receipts.ROOT/'audit.json'


def train():
    point_rows = original.source.point_rows

    def actual(point):
        r = point_rows(point)
        return original.source.Rows(r.x[:, :, [0, 8]], r.y)

    with patch.object(original.source, 'point_rows', actual):
        result = original.train()
    assert result == json.loads(AUDIT.read_text())['prior']
    return result


def run(slot):
    if slot == 'train':
        STATE.write_text(json.dumps(train(), allow_nan=False)+'\n')
        return
    with patch.multiple(original, ROOT=ROOT, STATE=STATE, train=lambda:json.loads(AUDIT.read_text())['prior']), \
            patch.object(score, 'ROOT', ROOT):
        if slot != 'score':
            print('CPU', original.generate(int(slot)))
            return
        score.report()
        result = json.loads((ROOT/'results.json').read_text())
        legacy = original.room.ROOT/'results.json'
        old = json.loads(legacy.read_text())
        assert result['scores']['cold'] == old['scores']['cold']
        for p in (legacy, AUDIT, Path(__file__)):
            result['hashes'][str(p.resolve().relative_to(Path.cwd()))] = score.base.digest(p)
        (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')


if __name__ == '__main__':
    run(sys.argv[1])
