import gzip
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.continual import arm_bearing as actor
from scripts.continual import arm_bearing_study as study


def test_translation_removed_and_subpixel_peak():
    pts = np.array([[30., 2.], [52., 17.], [123., 78.]])
    np.testing.assert_allclose(actor.relative(pts), actor.relative(pts+[-30, 77]))
    y, x = np.indices((12, 14), dtype=np.float32)
    p, _ = actor.peak(-((x-5.1)**2 + (y-4.24)**2))
    np.testing.assert_allclose(p, [5.1, 4.24], atol=1.e-5)


def test_registration_and_rejection():
    source = cv2.imread(str(actor.TEMPLATE))
    bearing = actor.Bearing(source)
    assert bearing.align(np.zeros_like(source)) is None
    blank = (np.zeros((424, 264), np.float32), np.zeros(4))
    assert bearing.measure(blank, True)[0] is None
    im = np.roll(bearing.template, (12, -14), axis=(0, 1))
    offset, score = actor.register(im, bearing.template, (46, 243, 184, 340), (0, 0), 46)
    np.testing.assert_allclose(offset, [-14., 12.], atol=.1)
    assert score > .995
    assert actor.predict({}, None) == 0.
    assert actor.collect([(np.ones(2), {}), (None, None)]) is None


def test_scores_and_input_separation():
    result = study.replay()
    assert result == json.loads((actor.ROOT/'results.json').read_text())
    assert result['models']['bearing'] == json.loads((actor.ROOT/'model.json').read_text())
    old = json.loads(Path('artifacts/cl831_rigid_landmarks/results.json').read_text())
    for here, there in zip(result['rows']['previous'], old['rows']['new'], strict=True):
        assert here['seed'] == there['seed'] and here['angle'] == there['target']
        assert here['frozen'] == pytest.approx(there['estimate'], abs=1.e-8)
    data = json.loads(gzip.decompress((actor.ROOT/'observations.json.gz').read_bytes()))
    train = {r['seed'] for r in data['training']}
    assert len(train) == 384
    base = data['panels']['fresh']
    for role, records in data['panels'].items():
        assert not train.intersection(r['seed'] for r in records)
        if role not in ('previous', 'fresh'):
            for a, b in zip(base, records, strict=True):
                assert a['seed'] == b['seed'] and a['grip'] == b['grip'] and a['angle'] == b['angle']
                assert a['first'] != b['first']
        image = cv2.imread(str(actor.ROOT/(role+'.png')))
        worst = result['scores'][role]['bearing']['worst_seed']
        receipt, = [r for r in records if r['seed'] == worst]
        assert sha256(image.tobytes()).hexdigest() == receipt['first']


def test_isolation_and_public_observer():
    from scripts.continual import arm_bearing_diagnostic as followup
    report = followup.report()
    assert report == json.loads((actor.ROOT/'diagnostic.json').read_text())
    rows = json.loads((actor.ROOT/'results.json').read_text())['rows']
    clean = report['rows']['both'][0]
    combined = rows['combined'][0]
    assert clean['angle'] == combined['angle']
    assert combined['bearing']-clean['bearing'] == pytest.approx(
        sum(report['patch_delta'])+report['geometry_delta'])
    assert report['scores']['both']['used'] == 24 and report['scores']['clutter']['used'] == 12
    assert report['posture']['opposite'] == report['posture']['n'] == 23
    blank = cv2.imread(str(actor.ROOT/'absent.png'))
    assert actor.estimate([blank]*5) == (0., False)
    frame = cv2.imread(str(actor.ROOT/'matched.png'))
    angle, used = actor.estimate([frame]*5)
    assert used and abs(angle-clean['angle']) < 1.
