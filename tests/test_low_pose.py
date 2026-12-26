from io import StringIO

import pytest
from scripts.continual import low_pose as tool

MOTOR = ('id,read_ms,cmd_shoulder_deg,cmd_elbow_deg,cmd_wrist_deg,enc_shoulder_deg,enc_elbow_deg,enc_wrist_deg\n'
         +''.join(f'1,{i*40},{i},0,0,{q},0,0\n' for i,q in enumerate((2,6,4,8,2))))
EYE = ('id,read_ms,frame_ms,dx_r,gap_r\n'
       +''.join(f'1,{i*40},{i*40},1,{q}\n' for i,q in enumerate((8,4,1,5,6))))


def test_only_previous_targets_and_no_extrapolation():
    _,t = next(tool.joints.read(StringIO(MOTOR)))
    assert tool.sample(t,-1) is None and tool.sample(t,161) is None
    assert tool.sample(t,0)==dict(q=0.,target=None)
    assert tool.sample(t,40)==dict(q=4.,target=-2.)
    assert tool.sample(t,60)==dict(q=3.,target=-1.)


def test_low_bracket_includes_turn_between_edges():
    r = tool.paired(EYE,MOTOR)['1']
    assert r['second'] is None
    a = r['first']
    assert a['bounds']==[0.,80.] and a['interval']==[0.,4.]
    assert [p['q'] for p in a['samples']]==[3.,4.,2.]
    early = tool.paired(EYE.replace('40,40,1,4','40,40,1,0'),MOTOR)['1']['first']
    assert early['interval'] is None and early['samples'][-1] is None


def test_bad_alignment_is_rejected():
    for text in (EYE.replace('1,80,','1,83,'),EYE.replace('1,80,','2,80,'),EYE.replace('80,1,1','81,1,1')):
        with pytest.raises(ValueError):
            tool.paired(text,MOTOR)
