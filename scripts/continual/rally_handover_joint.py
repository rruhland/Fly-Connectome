"""CL1980. Audit the archived controls over the entire shared callback interval."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import rally_handover_match as match
from .rally_handover_match import prior, focus


def checked(row, p, image):
    b = prior.branch(row, 'base')
    m = row['m']
    # The native fork writes zeros after finishing a miss, even if the match
    # engine kept issuing the stroke while waiting for its end-of-point call.
    count = len(b['refs'])
    assert count == min(len(b['q']), 46)
    verify(dict(row, m=dict(m, recovery=min(m.get('recovery') or 1.e8,
                                           m['t']+m['offset']+count))), p, image)


verify = match.verify_joint


if __name__ == '__main__':
    sys.setrecursionlimit(7000)
    files = focus.files() | {match.path(909), Path(__file__)}
    with patch.object(match, 'verify_joint', checked):
        match.run(1979, match.path(1979), files, focus.Focus, focus.ROLES)
