import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import landing_terms as study


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def test_interaction_is_distributed_equally():
    t = np.arange(64)
    y = np.array([((t&3)==3)*4+(t>>5)*6,np.full(64,9)])
    np.testing.assert_allclose(study.contribution(y),[[2,2,0,0,0,6],[0]*6])


def test_attribution_matches_full_minus_frozen():
    d = read(study.ROOT/'results.json.gz')
    assert study.old.src.pins(list(map(Path,d['pins'])))==d['pins']
    for stats in d['stats'].values():
        for line in stats.values():
            y = np.array(line['total'])[:64]
            np.testing.assert_allclose(study.contribution(y),line['contributions'],atol=1e-9)
    saves = [r for r in d['rows'][:88] if r['hits'][32]==0 and r['hits'][63]>0]
    assert len(saves)==5
    assert all(r['start_speed'][32]<=.05<r['start_speed'][63] and r['start_rise'][32]>=.05
               and r['hits'][59]>0 for r in saves)
