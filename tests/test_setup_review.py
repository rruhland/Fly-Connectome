import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest

from scripts.continual import setup_review as app

HEADER = ('id,read_ms,cmd_shoulder_deg,cmd_elbow_deg,cmd_wrist_deg,'
          'enc_shoulder_deg,enc_elbow_deg,enc_wrist_deg\n')


def write(root,seed):
    data = ''.join(f'{seed},{33*i},{seed*i/10},0,0,{i/12},0,0\n' for i in range(6))
    (root/'readings.csv').write_text(HEADER+data)


def test_saved_profile_preserves_examples_and_rejects_overlap(tmp_path):
    a,b = tmp_path/'a.json',tmp_path/'b.json'
    write(tmp_path,1)
    first = app.review(tmp_path,save=a)
    assert first['motion']['examples']==5
    with pytest.raises(ValueError,match='Repeated'):
        app.review(tmp_path,resume=a,save=b)
    assert not b.exists()
    write(tmp_path,2)
    saved = a.read_bytes()
    with pytest.raises(FileExistsError):
        app.review(tmp_path,resume=a,save=a)
    assert saved==a.read_bytes()
    second = app.review(tmp_path,resume=a,save=b)
    assert second['motion']['examples']==10 and second['motion']['activations']==2
    record = json.loads(b.read_text())
    assert app.Memory(record).save()==record
    assert app.Memory(record['linear']).save()==record['linear']
    for bad in ([[0]*38],[[float('inf')]*39],record['examples']*52):
        with pytest.raises(ValueError):
            app.Memory(dict(record,examples=bad))


def test_eviction_and_causal_update():
    m = app.Memory()
    for i in range(app.LIMIT+2):
        a,b = m.tick(np.repeat(float(i),3),np.repeat(i*.01,3))
        if not i:
            np.testing.assert_array_equal(a,b)
    assert len(m.history)==app.LIMIT
    assert m.history[0,0]==.01
    m.reset()
    a,b = m.tick(np.zeros(3),np.zeros(3))
    np.testing.assert_array_equal(a,np.zeros(3))
    assert len(m.history)==app.LIMIT


def test_offline_images_and_folder_errors(tmp_path):
    with pytest.raises(ValueError):
        app.review(tmp_path)
    copyfile(Path('artifacts/cl1200_frame_fit/0-original-empty.png'),tmp_path/'empty.png')
    report = app.review(tmp_path)
    assert report['placement']['back_mm']>0 and report['placement']['direction']=='up'
    assert 'motion' not in report
    with pytest.raises(ValueError):
        app.review(tmp_path,save=tmp_path/'new.json')
    (tmp_path/'side').mkdir()
    with pytest.raises(ValueError,match='both'):
        app.review(tmp_path)
    (tmp_path/'wrist').mkdir()
    for k in ('side','wrist'):
        copyfile(Path(f'artifacts/cl1189_held_frame/118403-{k}.png'),tmp_path/k/'a.png')
    assert app.review(tmp_path)['held']['flags']
