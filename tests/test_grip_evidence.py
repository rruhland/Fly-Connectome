"""CL1621. Optical controls, no transport or operator setup."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from scripts.continual import grip_evidence as detector

ROOT = Path('artifacts/cl1621_grip_evidence')


def test_missing_data_cannot_object():
    assert not detector.veto(None,None,.8)
    assert not detector.veto((None,0),(None,0),.25)
    assert not detector.veto((None,0),(None,0),3.5)
    assert detector.vote([dict(missing='range')]) is None
    assert detector.vote([dict(fixed=.3,moving=.78)]) is None
    assert detector.vote([dict(fixed=.85,moving=.88)]) is None
    assert detector.vote([dict(fixed=.9,moving=.1),dict(fixed=.5,moving=.95)])=='attached'


def test_same_thresholds_at_lower_coordinates():
    pytest.importorskip('cv2')
    before = np.random.default_rng(222).integers(15,235,(89,73),np.uint8)
    after = np.roll(before,16,axis=0)
    assert detector.veto((before,0),(after,0),1.)
    assert not detector.veto((before,0),(before,0),1.)
    assert not detector.veto((before,0),(after,0),2.)
    for original,extra in zip(detector.ORIGINAL[1:],detector.LOWER,strict=True):
        assert tuple(b-a for a,b in zip(original,extra,strict=True))==(0,0,16,16)


def test_all_stored_patches_match_pinned_observer():
    pytest.importorskip('cv2')
    from scripts.continual import grip_evidence_score as score
    data = score.load()
    result = score.score(data)
    assert result==json.loads((ROOT/'summary.json').read_bytes())
    assert result['commands']==1800
    for p in data['panels']:
        for r in p['rows']:
            q = r['probes']
            assert not q['no_hand']['veto']
            assert q['raw']['veto']==q['no_ball']['veto']
            assert q['raw']['veto']==(r['seed'] in (142018,142036))


def test_transfer_challenge():
    data = json.loads((ROOT/'transfer.json').read_bytes())
    for name,digest in data['pins'].items():
        assert sha256(Path(name).read_bytes()).hexdigest()==digest
    assert len(data['rows'])==36
    for r in data['rows']:
        check = r['check']
        if check:
            assert check['source']<check['stamp']<=r['ready']
            assert check['veto']==(detector.vote(check['scores'])=='attached')
        assert r['grade']['lower']==r['grade']['raw']
        assert r['grade']['lower_both']==r['grade']['raw_both']
        if r['research'] is None:
            assert r['grade']['lower_both']=='silent'
    assert data['total']['raw']['false']==26


def test_paired_graphic():
    pytest.importorskip('cv2')
    from scripts.continual import grip_evidence_view
    svg = (ROOT/'evidence.svg').read_text()
    assert svg==grip_evidence_view.render()
    images = ET.fromstring(svg).findall('{http://www.w3.org/2000/svg}image')
    assert len(images)==16
    assert all(img.attrib['{http://www.w3.org/1999/xlink}href'].startswith('data:image/png;')
               for img in images)
