import numpy as np

from scripts.continual import stroke_view as study
from scripts.continual.flight_lessons_score import load


def test_public_motion_and_incomplete_views():
    d = load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['rows']).items())
    r = d['rows'][0]
    views = r['views'][:2]+[[]]
    y = study.predict(views,r['poses'])
    assert y['first']==r['pred']['first'] and y['both']==y['second']==0.
    u,stops = study.commands(0,0)
    assert len(u)==stops[-1] and np.allclose(u[stops[0]-1],0.)
