"""CL1759. Locked exploratory follow-up to a rejected Ready selector.

Origin. After the 88-offer screen and exploratory placement and spin stress,
all six offers with simultaneous nominal and minimum improvement at both
heights and no regression at any tested point or extra rapid turns allowed
one of the two furthest positive movement cells. All six had average public
three-read step response above .45, the center of CL1608's response feature.
Among these two cells, [3, 2] gave the higher nominal score on those faster
arms. This choice used evaluation outcomes. It is a new hypothesis.

Lock before disjoint archive check. Test [3, 2] on all estimates above .45,
original otherwise. Each attempt starts with CL1750 table conditioning
from the latest 60 Ready receipts. Keep this route for the entire attempt,
including after optical revision. Preserve active encoder updates. Compare
original, gated, reversed eligibility, unconditional and the two matched
original/gated policies with the active observer frozen. Fixed film and
direct joint rates as in CL1759. Same 13 timing grades and motion checks.

Use prior CL1705 and CL1709, 24 offers each, checking unmodified historical
commands and contacts. Also reissue each launch under one independently
sampled fast and one slow response from CL1710 (fresh RNG seed 175902),
reconstructing Ready on that body. Do not count these as new launches.
Require no displaced openings, higher powers and timing minima at both
thresholds and no extra rapid measured turns vs unmodified, separately on
the original and reassigned arms. For specificity compare to unconditional
and reversed eligibility. Reject on failure, no fallback search.
"""
from hashlib import sha256
import gzip
import json

import numpy as np

from . import lift_archive as fit

FIT_HASH = "17b7bd24eb09bc9601b1eaa3dcf7c45d40af4d2c94aacd5c1e63aff0ba8db248"
ROLES = ("base", "gate", "reverse", "always", "base_fixed", "gate_fixed")
INDEX = 14  # zero-based in archive, policy number 15 in the held film report
CENTER = .45


def load():
    data = fit.FIT.read_bytes()
    assert sha256(data).hexdigest() == FIT_HASH
    cell = json.loads(gzip.decompress(data))["archive"][INDEX]
    assert cell["cell"] == [3, 2]
    return np.array(cell["gains"])


def ready_speed(state):
    return float(np.mean(fit.key(state)[:, 2]))


def choose(state):
    fast = ready_speed(state) > CENTER
    return np.array([False, fast, not fast, True, False, fast])


def policies(state, gains):
    return choose(state)[:, None, None]*gains
