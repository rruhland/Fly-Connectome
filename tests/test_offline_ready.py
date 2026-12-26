import json
from pathlib import Path
from shutil import copyfile

import pytest
from scripts.continual import offline_ready as app

HEADER = ('id,read_ms,cmd_shoulder_deg,cmd_elbow_deg,cmd_wrist_deg,'
          'enc_shoulder_deg,enc_elbow_deg,enc_wrist_deg\n')


def session(root,k):
    (root/'readings.csv').write_text(HEADER+''.join(
        f'{k},{33*i},{k*i/10},0,0,{i/12},0,0\n' for i in range(10)))
    (root/'optical.csv').write_text('id,read_ms,frame_ms,gap_r,dx_r\n'+''.join(
        f'{k},{33*i},{33*i-10},{gap},{k/10}\n'
        for i,gap in enumerate([13,12,10,8,5,2,4,6,5,3,2,4],-2)))


def test_split_and_reset(tmp_path):
    a,b = tmp_path/'a.json',tmp_path/'b.json'
    session(tmp_path,1)
    report = app.review(tmp_path,save=a)
    assert report['camera']['lessons']==1
    with pytest.raises(ValueError,match='Repeated camera'):
        app.review(tmp_path,a,b)
    assert not b.exists()
    session(tmp_path,2)
    carried = app.review(tmp_path,a,b)
    fresh = app.review(tmp_path,a,new_view=True)
    assert carried['camera']['lessons']==2
    assert fresh['camera']['lessons']==1
    assert fresh['motion']==carried['motion']
    with pytest.raises(FileExistsError):
        app.review(tmp_path,a,b)


def test_invalid_pair_and_memory(tmp_path):
    session(tmp_path,1)
    profile = tmp_path/'profile.json'
    app.review(tmp_path,save=profile)
    payload = json.loads(profile.read_text())
    payload['camera']['responses'] = -1
    profile.write_text(json.dumps(payload))
    with pytest.raises(ValueError,match='statistics'):
        app.review(tmp_path,profile)
    path = tmp_path/'readings.csv'
    path.write_text(path.read_text().replace('1,33,','1,34,'))
    with pytest.raises(ValueError,match='do not match'):
        app.review(tmp_path)
    path.unlink()
    assert app.review(tmp_path)['camera']['lessons']==1


def test_missing_views(tmp_path):
    with pytest.raises(ValueError,match='No saved'):
        app.review(tmp_path)
    copyfile(Path('artifacts/cl1200_frame_fit/0-original-empty.png'),tmp_path/'empty.png')
    assert 'placement' in app.review(tmp_path)
    (tmp_path/'side').mkdir()
    with pytest.raises(ValueError,match='both'):
        app.review(tmp_path)


def test_no_lesson_from_absent_activation_or_incomplete_rise(tmp_path):
    session(tmp_path,1)
    path = tmp_path/'optical.csv'
    lines = path.read_text().splitlines()
    path.write_text('\n'.join(lines[:-3]))
    r = app.review(tmp_path)['camera']
    assert 'revised' in r['rows'][0] and not r['lessons']
    path.write_text('\n'.join(lines[:3]+lines[4:]))
    r = app.review(tmp_path)['camera']
    assert not r['lessons'] and 'early' not in r['rows'][0]
