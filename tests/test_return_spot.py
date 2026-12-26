from io import StringIO
import json
from pathlib import Path
import subprocess

import pytest

from scripts.continual import return_spot as spot

HEADER = 'id,read_ms,frame_ms,gap_r,dx_r\n'


def test_no_learning_before_next_frame_confirms_second_low():
    h = spot.History()
    d = spot.Drop(h)
    for i,gap in enumerate([6,2,5,6,3]):
        d.observe(i*32,i*32-12,gap,float(i))
        assert not h.count
    d.observe(160,148,5,5)
    assert h.count==1 and h.shift==4.
    assert d.result['forecast']['online']==0.
    d.observe(192,180,2,0)
    d.observe(224,212,6,0)
    assert h.count==1
    next_drop = spot.Drop(h)
    next_drop.observe(0,-12,7,-1.)
    assert next_drop.result['forecast']==dict(first=3.,online=3.,fixed=-1.)
    h.learn(-2)
    assert h.predict(0)==dict(online=1.,first=4.,fixed=0.)


def test_incomplete_input_cannot_create_a_lesson():
    rows = spot.replay(StringIO(HEADER+'1,0,-15,,\n1,34,10,6,1\n2,0,-12,6,0\n'))
    assert 'forecast' not in rows['1'] and rows['2']['n']==0
    d = spot.Drop(spot.History())
    for t,gap in zip([0,32,145,177,210],[5,1,5,2,5]):
        d.observe(t,t-15,gap,0.)
    assert 'target' not in d.result


@pytest.mark.parametrize('rows',[
    '1,0,10,6,0', '1,0,-10,6,nan', '1,0,-10,6,0\n1,1,-20,6,0',
    '1,0,-10,6,0\n2,0,-10,6,0\n1,20,10,6,0'
])
def test_disordered_or_invalid_camera_logs(rows):
    with pytest.raises(ValueError):
        spot.replay(StringIO(HEADER+rows+'\n'))


def test_memory_scope_and_sign():
    code = """
    const {update,correction:c}=require('./scripts/continual/drift_memory.cjs');
    console.log(JSON.stringify([update('first',.1,.3),update('drift',.1,.3),
       c(2,null),c(-2,.24),c(2,.16),c(2,.24),c(-2,-.24)]));
    """
    assert json.loads(subprocess.check_output(['node','-e',code]))==[.1,.2,0,0,0,2,-2]
    code = """
    const {correction:c}=require('./scripts/continual/spot_control.cjs');
    console.log(JSON.stringify([c(2,null),c(-2,2),c(2,1),c(2,2),c(-2,-2)]));
    """
    assert json.loads(subprocess.check_output(['node','-e',code]))==[0,0,0,2,-2]


@pytest.mark.parametrize('study,role',[(1117,'drift'),(1119,'online')])
def test_paired_histories(study,role):
    data = json.loads(next(Path('artifacts').glob(f'cl{study}_*/results.json')).read_text())
    for k in (role,'first','carry'):
        assert len(data['groups'][k])==32 and len(data['waits'][k])==4
        assert not any(r['allowed'] or r['wrote'] for r in data['waits'][k])
    assert data['passed']==all(data['checks'].values())
    for g in range(4):
        for k in (role,'first'):
            rows = [r for r in data['groups'][k] if r['group']==g]
            assert [r['offer'] for r in rows]==list(range(8))
            assert rows[0]['receipt']['offset']==0


def test_desk_replay_uses_archived_motions_only_for_audit():
    from scripts.continual import desk_replay as replay
    def load(name):
        return StringIO(subprocess.check_output(['git','show',replay.SOURCE+name],text=True))
    d = replay.review(load('optical.csv'),load('readings.csv'))
    camera = json.loads(next(Path('artifacts/cl1118_return_spot').glob('results.json')).read_text())
    assert d['summary']==camera['scores']['desk']
    for key in ('51','52'):
        m = d['attempts'][key]['motion']
        assert m['first']['speed_mm_s']>0>m['second']['speed_mm_s']
        assert m['second']['same_pitch_targets']
    assert replay.at_low([],125) is None
    assert replay.at_low([(0,0,[]),(90,0,[]),(120,0,[])],100) is None


def test_use_verified_frame_when_two_arrive_together():
    from scripts.continual.return_spot_score import simulate
    def mark(i,read,verified=False):
        return dict(gate=dict(stamp=i*.03,read=read,verified=verified),ball=[i,2,2],face=[0,10])
    d = [mark(i,i*.03) for i in range(5)] + [mark(5,.20),mark(6,.20,True)]
    r = simulate([dict(seed=1,detections=d)])[1]
    assert r['forecast']['online']==3
