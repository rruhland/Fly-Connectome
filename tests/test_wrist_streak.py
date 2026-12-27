"""Passive observations only. No simulator or devices needed to rerun these checks."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from scripts.continual import wrist_streak as wrist
from scripts.continual import wrist_streak_images as images
from scripts.continual import wrist_streak_pixels as pixels
from scripts.continual import wrist_streak_score as score


def frames():
    return [wrist.Frame(.032*i, .032*i+.012, True, .032*i-.002,
                        (50., 40.+dy, 20.), (i/10, -.1, 0.))
            for i, dy in enumerate([0.]*12 + [12., 34., 69., 113.])]


def simple():
    return dict(carry=wrist.Memory(), optics=wrist.Memory(arm=False))


def test_blur_requires_an_actual_color_component():
    cv2 = pytest.importorskip('cv2')
    still = np.full((130, 90, 3), 130, np.uint8)
    blank = still.copy()
    mark = (45., 60., 15.)
    cv2.circle(still, (45, 60), 15, (15, 126, 248), -1)
    blur = np.uint8(np.mean([np.roll(still, j, axis=0) for j in range(-24, 25)], axis=0))
    assert pixels.extent(still, mark) == 0.
    assert pixels.extent(blur, mark) > 1.1*mark[2]
    assert pixels.extent(blank, mark) is None
    assert pixels.extent(blur, None) is None


def test_irregular_gravity_chord():
    pause = np.array([10., 50., 20.])
    def point(t):
        return (10.-30*t, 50.+120*t+4905*t*t, 20.)
    a, b, c = [wrist.Frame(t, t+.01, True, t, point(t), (0.,)*3) for t in (.093, .125, .173)]
    line, guess, _ = wrist.forecast(a, b, c.wrist, c.encoder, pause)
    np.testing.assert_allclose(guess, c.mark[:2], rtol=0., atol=1.e-12)
    assert line[1] < guess[1]


def test_no_current_labels_or_same_batch_lessons():
    data = frames()
    data[-2] = replace(data[-2], read=data[-1].read)
    clean = wrist.observe(data, simple())
    data[-2] = replace(data[-2], visible=False, mark=None)
    data[-1] = replace(data[-1], visible=False, mark=(20., 900., 20.))
    changed = wrist.observe(data, simple())
    assert changed == clean
    assert clean[-2]['state'] == clean[-1]['state'] == 'ready'
    assert clean[-2]['anchor'] == clean[-1]['anchor'] == data[-3].stamp
    assert clean[-2]['lessons'] == clean[-1]['lessons']
    assert not wrist.check(clean[-1], None, 100.)['both']


def test_duplicate_old_future_and_skewed_packets():
    data = frames()
    clean = wrist.observe(data, simple())
    for t, reason in [(data[-2].wrist, 'reused'), (data[-2].stamp, 'older')]:
        p = replace(data[-1], wrist=t, mark=data[-2].mark)
        assert wrist.observe(data[:-1]+[p], simple())[-1]['state'] == reason
    p = replace(data[-1], read=data[-1].read+.080)
    assert wrist.observe(data[:-1]+[p], simple())[-1]['state'] == 'skew'
    for t in (data[-2].wrist, data[-1].read+.001):
        with pytest.raises(ValueError):
            wrist.observe(data[:-1]+[replace(data[-1], wrist=t)], simple())
    assert clean[-1]['lessons']['carry'] == 2


def test_reset_and_between_controls_preserve_prior():
    basis = simple()
    session = wrist.Session(basis)
    one = session.offer(frames())
    two = session.offer(frames())
    n = two[0]['lessons']
    assert n['carry'] == n['cold'] == n['between'] == 3
    assert n['reset'] == n['fixed'] == basis['carry'].lessons == 0
    assert two[-1]['lessons']['between'] == 3
    assert one[-1]['points']['carry'] == two[-1]['points']['reset']
    assert two[-1]['points']['carry'] != two[-1]['points']['reset']


def test_hidden_exposure_times_and_distractors_cannot_train():
    r, samples = score.read(4, [])
    data = score.public(r, samples)
    changed = deepcopy(samples)
    for item in changed.values():
        item['exposure'] = [100.]
        item['cases'] = {}
    assert data == score.public(r, changed)
    assert score.public(r, samples, True) == score.public(r, changed, True)
    assert data != score.public(r, changed, True)
    for mode in (False, True):
        full = wrist.observe(score.public(r, samples, mode), simple())
        assert full[:-2] == wrist.observe(score.public(r, samples, mode)[:-2], simple())


def test_conditions_for_a_match():
    row = dict(state='ready', radius=20., last_y=40., points=dict(carry=[10., 60.]))
    for x, y, length, descent, both in [(10.,60.,22.,True,True), (10.,60.,21.,True,False),
            (10.,46.,44.,False,False), (21.,60.,30.,True,False)]:
        q = wrist.check(row, (x, y, 18.), length)
        assert q['descent'] == descent and bool(q['both']) == both
    for reason in ('skew','older','absent','reused','anchor','interval'):
        assert not wrist.check(dict(row, state=reason), (10.,60.,18.), 25.)['both']


def test_recompute_every_forecast_and_all_grades():
    result = images.load(score.ROOT/'results.json.gz')
    assert score.compute() == result
    events = result['events']
    assert len(events) == 28*3*2
    for name, study in result['summary'].items():
        groups = study['groups']
        assert groups['primary']['n'] == 24 and groups['interrupted']['n'] == 12
        assert groups['costly']['n'] == 4 and groups['holds']['n'] == 12
        choices = [e for e in events if e['name'] == name and e['index'] < 24 and e['slot'] == 0]
        for row in choices:
            lead = row['true_lead_ms']
            if lead is not None and lead <= 0 and row['state'] == 'ready':
                assert row['seed'] in groups['primary']['stale']
            for q in row['exams'].values():
                assert not q['both'] or q['streak'] and q['descent'] and q['measured']


def test_numeric_review_reproduction_and_hold_rejection():
    from scripts.continual import wrist_streak_review as review
    data, simulated = review.compute()
    assert data == images.load(score.ROOT/'clock.json.gz')
    assert review.package(simulated) == (score.ROOT/'wrist-clock.zip').read_bytes()
    gaps = review.clock.timing(simulated)['gaps']
    assert len(gaps) == 2 and gaps[0]['lead_ms'] > gaps[0]['minus16_ms'] > gaps[0]['minus32_ms']
    j = gaps[0]['index']
    no_watch = deepcopy(simulated)
    no_watch['onset']['wrist'][j] = None
    assert review.clock.timing(no_watch)['gaps'][0]['lead_ms'] is None
    no_watch['onset']['wrist'][j] = [1.e7]*2
    with pytest.raises(ValueError):
        review.clock.timing(no_watch)


def test_numeric_reader_packaged_cli(tmp_path):
    import json
    import subprocess
    import sys
    from zipfile import ZipFile
    with ZipFile(score.ROOT/'wrist-clock.zip') as z:
        for name in ('review.pyz','simulated.json'):
            z.extract(name, tmp_path)
    choose = [sys.executable,'-I','-B',str(tmp_path/'review.pyz'),'--json']
    data = json.loads(subprocess.check_output(choose+[str(tmp_path)]))
    assert len(data['reports'][0]['gaps']) == 2 and str(tmp_path) not in json.dumps(data)
    (tmp_path/'bad.json').write_text('[]')
    (tmp_path/'link.json').symlink_to(tmp_path/'simulated.json')
    out = subprocess.run(choose+[str(tmp_path)],capture_output=True)
    assert out.returncode == 1
    assert sum(bool(row.get('skipped')) for row in json.loads(out.stdout)['reports']) == 2


def test_full_component_ignores_small_distractor():
    from scripts.continual.wrist_streak_component import component
    pytest.importorskip('cv2')
    im = np.full((150,200,3), 150, dtype=np.uint8)
    im[:8,:15] = (15,126,248)
    assert component(im) is None
    im[30:90,110:150] = (15,126,248)
    x,y,r = component(im)
    assert (x,y) == (129.5,59.5) and r == pytest.approx(np.sqrt(2400/np.pi))


def test_recompute_component_challenge():
    from scripts.continual import wrist_streak_component_score as study
    data = study.compute()
    assert data == images.load(score.ROOT/'component.json.gz')
    assert len(data['events']) == 2*16*3
    for r in data['events']:
        tests = r['exams']
        for k, prior in tests['original'].items():
            expected = prior if prior['measured'] else tests['component'][k]
            assert tests['fallback'][k] == expected
