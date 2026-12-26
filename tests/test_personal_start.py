import json
from pathlib import Path
import numpy as np
import pytest

from scripts.continual import opening_replay,offline_ready


@pytest.mark.parametrize('folder,used', [('cl1241_personal_start',set(range(41,59))),
                                          ('cl1242_separate_start',set(range(51,59))-{56})])
def test_offline_arm_memory_matches_simulation_source(tmp_path,folder,used):
    raw = opening_replay.arm.logs.recorded().splitlines()
    rows = [r for r in raw[1:] if int(r.split(',')[0]) in used]
    assert set(int(r.split(',')[0]) for r in rows)==used
    (tmp_path/'readings.csv').write_text('\n'.join([raw[0],*rows])+'\n')
    saved = tmp_path/'memory.json'
    offline_ready.review(tmp_path,save=saved)
    payload = opening_replay.profile(json.loads(saved.read_text()))
    actual = json.loads((Path('artifacts')/folder/'source.json').read_text())
    assert actual['updates']==payload['updates']
    for key in ('mean','P'):
        np.testing.assert_array_equal(actual[key],payload[key])
