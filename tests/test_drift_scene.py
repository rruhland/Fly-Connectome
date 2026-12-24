from unittest.mock import patch

from scripts.continual import drift_scene as scene
from scripts.continual.flight_lessons_score import load


def test_rotation_and_no_unrelated_recall():
    entries = [dict(key=0,offset=2.,raw=1.)]
    with patch.object(scene.vision,'register',return_value=None):
        out,hits = scene.predict(entries,1,4.,9.,None)
        assert not hits and out['combined'] is None and out['pooled']==9.
    with patch.object(scene.vision,'register',return_value=dict(rotation=5.,inliers=20)):
        out,hits = scene.predict(entries,1,4.,9.,2.)
        assert out['combined']==1.5 and out['registered']==1. and out['reverse']==11.


def test_scene_scores_and_temporal_order():
    d = load(scene.ROOT/'results.json',set())
    for row in d['rows']:
        assert all(m['index']<row['j'] for m in row['matches'])
    assert all(d[k]==v for k,v in scene.grade(d['rows']).items())
