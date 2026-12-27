"""CL1792. Test the image measurement separately from the passive renderer."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import side_mix as model


def test_known_acceleration_and_disallowed_history():
    r = 20.
    assert model.predict([], .1, r) is None
    assert model.predict([(0.,[7,12]),(.03,[7,12])], .05, r) is None
    marks = [(0.,[7,12]),(.03,[8,24])]
    np.testing.assert_allclose(model.predict(marks,.06,r),[9,36+9.81*.03**2*r/.02])
    assert model.predict(marks,.25,r) is None


def test_occupancy_requires_pixels_and_motion():
    pytest.importorskip('cv2')
    y,x = np.ogrid[:180,:160]
    base = np.full((180,160,3),160.,dtype=np.float32)
    c = np.array([16.,112.,219.],np.float32)
    setup = c,12.,base
    def sample(centers):
        covers = np.array([(x-80)**2+(y-h)**2<=144 for h in centers])
        return (base+(c-base)*covers.mean(0)[...,None]).astype(np.uint8)
    assert model.locate(base,setup,[80,90]) is None
    assert model.locate(sample([90]),setup,[80,90]) is None
    im = sample(range(73,108))
    mark = model.locate(im,setup,[82,92])
    np.testing.assert_allclose(mark['center'],[80,90],atol=.05)
    assert .85<mark['area']<1.05
    assert model.locate(im,setup,[112,90]) is None


def test_moving_impostors_fail_identity_screen():
    results = json.loads(Path('artifacts/cl1792_side_mix/results.json').read_bytes())['stats']
    local = results['learn']
    assert len(local['lost']['recovered'])==6
    assert local['lost']['impostors']==dict(empty=0,still=0,left=6,right=6)
    assert not local['passive'] and not local['waits']['accepted']
    assert len(results['color']['lost']['recovered'])==2
    assert len(results['flat']['lost']['recovered'])==4
