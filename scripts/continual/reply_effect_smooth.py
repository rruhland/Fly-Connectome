"""CL1829. Preserve the acquired travel with a gradual change of joint speed."""
from pathlib import Path

import numpy as np

ROOT = Path('artifacts/cl1829_reply_effect')
PLAN = ROOT/'PROTOCOL.md'
GAME = ROOT/'games.json.gz'
WEIGHT = np.sin((np.arange(6)+.5)*np.pi/6)**2
BLEND = WEIGHT[:3].copy()
WEIGHT = WEIGHT/WEIGHT.sum()


def resume(old, replacement, k):
    """Blend the first three velocities. Amortize travel error across six writes."""
    assert 1 <= k <= 4
    tape = replacement.copy()
    tape[:k] = old[:k]
    tape[k:k+3] = old[k:k+3]+BLEND[:, None]*(replacement[k:k+3]-old[k:k+3])
    gap = (replacement[:k+3]-tape[:k+3]).sum(0)
    tape[k:k+6] += WEIGHT[:, None]*gap
    return np.clip(tape, -.8, .8)
