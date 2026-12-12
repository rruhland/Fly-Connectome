import numpy as np
from scripts.experimental import tt1410_short_preparation as trial, tt1411_block_trajectories as audit


def test_factors_and_onsets():
    report = trial._read(trial.ROOT/'summary.json')
    assert report['protocol'] == trial._hash(trial.PLAN)
    assert trial.design() == trial._read(trial.PLAN)
    for row in report['rows']:
        tape = np.array(row['u'])
        np.testing.assert_array_equal(tape[:,3:12],np.repeat(tape[:1,3:12],5,axis=0))
        np.testing.assert_array_equal(tape[1,:3,0],.8)
        np.testing.assert_array_equal(tape[2,:3,3],-.8)
        np.testing.assert_array_equal(tape[3,:3,[0,3]],-tape[4,:3,[0,3]])
        assert row['onset_q'][3][0] > row['onset_q'][0][0]
        assert row['onset_q'][3][3] < row['onset_q'][0][3]


def test_public_availability_and_all_trajectories():
    report = trial._read(audit.ROOT/'summary.json')
    rows = report['rows']
    assert len(rows)==9 and sum(r['paid'] for r in rows)==2
    assert report['pilot'] == trial._hash(trial.ROOT/'summary.json')
    assert report['wins']==[0,0,1,2,0] and report['repeat']==[0,0,0,1,0]
    assert report['improved']==3
    short = [r for r in rows if r['delay']<=14]
    assert [r['seen'] for r in short]==[-10,-9,-9,-12]
    assert [r['block'] for r in short]==[-8,-7,-7,-8]
    assert all(r['radius_mm']>89 and r['separation']['velocity'][1]<0 for r in short)
