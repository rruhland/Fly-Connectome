from pathlib import Path
import sys

import numpy as np

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(limit, 4000))
from scripts.experimental import tt1920_short_warning as W
sys.setrecursionlimit(limit)


def test_warning_uses_only_packets_through_decision():
    arm = W.R.Arm()
    ticks = [dict(x=[.2, -.9 - j * .05, 1., .5, -3., 1.],
                  q=[.1 * j, -1.2, -1.1, .5, -.1, -.1],
                  ref=[.1 * j, -1.2, -1.1, .4, -.1, -.1])
             for j in range(15)]
    issue, full = W.public_cues(ticks, arm)
    assert 4 <= issue < len(ticks) - 1
    limited_issue, limited = W.public_cues(ticks[:issue + 1], arm)
    assert issue == limited_issue
    for key in W.ROLES:
        np.testing.assert_array_equal(full[key], limited[key])
    assert W.public_cues(ticks[:issue], arm)[0] is None


def test_receipt_counts_and_conservative_comparison():
    summary = W._read(W.ROOT / 'summary.json')
    assert all(W._hash(Path(path)) == digest for path, digest in summary['pins'].items())
    assert (summary['archived']['n'], summary['archived']['target']) == (214, 36)
    assert (summary['train'], summary['held']) == (108, 106)
    assert summary['archived']['min_contact_lead_ms'] >= 90
    models = summary['models']
    landing = models['landing_proxy']['held']
    assert landing['warned'] == dict(n=5, target=3, wins=0, other_losses=2)
    assert landing['quiet'] == dict(n=101, target=11, wins=59, other_losses=31)
    assert min(landing['target_alert_lead_ms']) > 120
    assert models['arrival_camera']['held']['warned']['wins'] == 3
    assert summary['intervals']['auc_gain'][0] < 0 < summary['intervals']['auc_gain'][1]
