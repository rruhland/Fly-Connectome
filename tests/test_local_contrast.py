from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.continual import local_contrast as study, local_contrast_score as score


def test_direction_ignores_shared_offset_and_downweights_variable_channels():
    sample = np.array([[60.,10.,0.],[140.,10.,0.],[0.,0.,0.],[80.,0.,0.]])
    w = study.direction(sample,2,True)
    assert w[1]>w[0]>0
    assert study.direction(sample,2,False)[0]>w[0]
    np.testing.assert_allclose(study.direction(sample+17.,2,True),w)
    np.testing.assert_array_equal(study.direction(np.ones_like(sample),2,True),np.zeros(3))


def test_common_grants_and_negative_challenges():
    data = score.panel.sim.play.read(score.DATA)
    d = json.loads((score.ROOT/'results.json').read_text())
    assert all(sha256(Path(p).read_bytes()).hexdigest()==h for p,h in d.pop('hashes').items())
    assert score.grade(data)==d
    assert len(data['archive'])==40 and len(data['fresh'])==120
    assert len(d['wins'])==8 and not d['lost'] and len(d['new'])==6 and not d['passed']
    assert d['restored']==[86907,86915]
