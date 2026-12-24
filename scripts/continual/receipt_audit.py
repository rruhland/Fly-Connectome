"""CL951. Quantify the two effects of sampling the wrong phase column."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json

import numpy as np

from . import body_diversity as body, motion_prior as old, table_receipts as corrected
from .table_receipts import ROOT, table
from .ready_response import audit


def compare():
    start = process_time()
    files = {Path(__file__), Path(body.__file__), Path(table.__file__), Path(corrected.__file__),
             Path(old.__file__), ROOT/'PROTOCOL.md', corrected.PRIOR, old.PRIOR, body.STATE, table.DONOR}
    games = body.sim.play.read(table.DONOR)['games']
    previous, actual = [], []
    for g in games:
        for point in g['points']:
            previous.append(table.point_rows(point).x[:, :, :2].sum(2))
            actual.append(corrected.current(point).sum(2))
    a, b = np.vstack(previous), np.vstack(actual)
    changed = (abs(a-b) > 1.e-10).any(axis=1)
    active = (np.maximum(abs(a), abs(b)) > 1.e-10).any(axis=1)
    legacy = json.loads(body.STATE.read_text())
    assert legacy == body.train()
    original = table.point_rows

    def retime(point):
        r = original(point)
        return table.Rows(r.x[:, :, [0, 8]], r.y)

    with patch.object(table, 'point_rows', retime):
        new = body.train()
    effects = {}
    for k in legacy:
        effects[k] = {field: float(abs(np.subtract(new[k][field], legacy[k][field])).max())
                      for field in ('mean', 'P')}
    timing = []
    for path, rows in zip((old.PRIOR, corrected.PRIOR), (previous, actual), strict=True):
        matrix = old.moments(rows)
        np.testing.assert_allclose(matrix, json.loads(path.read_text())['lags'], atol=1.e-12, rtol=0.)
        timing.append((np.trace(matrix, axis1=1, axis2=2)/3).tolist())
    result = dict(count=len(a), active=int(sum(active)), changed=int(sum(changed)), points=len(actual),
                  prior=new, maximum_change=effects, timing=timing, cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())): audit.digest(p) for p in files})
    (ROOT/'audit.json').write_text(json.dumps(result, allow_nan=False)+'\n')
    print(len(a), sum(active), sum(changed), len(actual), effects, [row[:3] for row in timing], result['cpu'])


if __name__ == '__main__':
    compare()
