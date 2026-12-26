"""CL1611. Offline review of synthetic Ready records."""
import gzip
import json
from math import radians

import pytest

from scripts.continual import ready_review as review, ready_review_score as score


@pytest.fixture
def examples():
    path = score.base.SOURCE/"cl1420/vision/local/part-0.json.gz"
    raw = json.loads(gzip.decompress(path.read_bytes()))
    return [score.example(score.base.convert(r), i) for i, r in enumerate(raw[:3])]


def test_interrupted(examples):
    session = review.Review()
    first, second = [session.read(record) for record in examples[:2]]
    assert not first["learned_changes"] and first["tail"] == second["tail"] == 1
    state = session.updating.profile.save()
    assert session.read(examples[2])["lesson"] == "interrupted"
    assert state == session.updating.profile.save()
    assert not session.frozen.profile.records


def test_html_never_reflects_metadata(examples):
    examples[0]["summary"]["private"] = "<script>alert(1)</script>"
    page = review.html([review.Review().read(examples[0])])
    assert "<script>" not in page and str(score.HOME[0]) not in page
    assert "learned" in page and "Offline review" in page


def test_motion():
    log = [dict(q=[0.,radians(x),0.,0.,0.]) for x in [5.,4.,6.,3.,10.]]
    assert review.after_cut(log) == 2.
    assert review.after_cut(log[:1]) is None


def test_wrong_clock(examples):
    session = review.Review()
    session.read(examples[1])
    with pytest.raises(ValueError, match="ordered"):
        session.read(examples[0])


def test_not_a_drop(examples):
    demo = examples[0]
    demo["summary"]["demo"] = True
    with pytest.raises(ValueError, match="non-demo"):
        review.Review().read(demo)
