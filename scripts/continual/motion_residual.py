"""CL859. Carry the component of inverse experience left after command arithmetic."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import desk_return as desk

ROOT = Path('artifacts/cl859_motion_residual')
STATE = ROOT/'state.json.gz'
ROLES = ('residual', 'rotated', 'confidence', 'omit')
COMMAND = [0, 3, 6, 7]
BODY = [1, 2, 4, 5]


def remove_commands(x, y):
    """The outcomes are recorded increments, grouped in triples at each time."""
    u = x[:, COMMAND]
    z = np.column_stack((x[:, BODY], y))
    residual = z - u @ np.linalg.lstsq(u, z, rcond=None)[0]
    design = np.zeros_like(x)
    design[:, BODY] = residual[:, :-1]
    return design, residual[:, -1]


def project(rows, n):
    samples = [desk.observations(r) for r in rows]
    gram = np.zeros((n, 8, 8))
    rhs = np.zeros((n, 8))
    other = np.zeros_like(rhs)
    exposure = []
    for h in range(1, n+1):
        pairs = [(np.concatenate((((r[h:]-r[:-h])/h)[:, None], f[h:, :3], f[:-h]), axis=1),
                  d[:-h]) for r, f, d in samples if len(r) > h]
        x, y = map(np.concatenate, zip(*pairs))
        x = x.transpose(0, 2, 1).reshape(-1, 8)
        y = y.ravel()
        z, error = remove_commands(x, y)
        exposure.append(dict(n=len(y), energy=float(y@y), residual=float(error@error)))
        if h <= 2:
            np.testing.assert_allclose(error, 0., atol=1e-10)
            continue
        gram[h-1] = z.T @ z
        rhs[h-1] = z.T @ error
        other[h-1] = z.T @ np.roll(error.reshape(-1, 3), 1, axis=1).ravel()
    return gram, rhs, other, exposure


def acquire():
    original = json.loads(gzip.decompress(desk.STATE.read_bytes()))
    assert desk.acquire() == {k: v for k, v in original.items() if k != 'cpu'}
    files = [desk.STATE, Path(desk.__file__), Path(__file__), ROOT/'PROTOCOL.md']
    histories = [desk.SOURCE/f'part-{stream}-1.json.gz' for stream in (0, 1)]
    rows = [r for path in histories for r in json.loads(gzip.decompress(path.read_bytes()))
            if r['role'] == 'recall']
    g, b = map(np.asarray, original['roles']['baseline'])
    u, v = map(np.asarray, original['roles']['native'])
    u[:2], v[:2] = g[:2], b[:2]
    c = np.linalg.solve(g, b[..., None])
    gram, rhs, rotated, exposure = project(rows, len(g))
    confidence = b+(gram@c)[..., 0]
    arms = dict(residual=(g+gram, b+rhs), rotated=(g+gram, b+rotated),
                confidence=(g+gram, confidence), omit=(u, v))
    return dict(roles={k: [a.tolist() for a in pair] for k, pair in arms.items()},
                ids=original['ids'], exposure=exposure,
                pins={str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest()
                      for p in files+histories})


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    start = process_time()
    slot = int(sys.argv[1])
    if slot == -1:
        data = acquire()
        data['cpu'] = process_time()-start
        STATE.write_bytes(gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0))
        print(data['exposure'][:4])
    else:
        with patch.multiple(desk.job, ROOT=ROOT, STATE=STATE, ROLES=ROLES):
            desk.job.run(slot)
