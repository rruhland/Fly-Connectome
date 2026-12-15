import numpy as np
from scripts.continual import early_drive as d, drive_score


def test_postures_per_time_interval():
    rows = np.zeros((24,21))
    rows[:,0] = np.repeat(np.arange(4.),6)
    rows[:,8] = np.tile([0.,0.,.2,.4,.6,.8],4)
    rows[:,18] = np.tile([.02,.01,.03,.04,.05,.06],4)
    opt = d.select(rows,np.zeros(5),lambda row:row[8]!=.4)
    assert len(opt)==12
    for t in range(4):
        np.testing.assert_array_equal(opt[opt[:,0]==t,8],[0.,.2,.6])
    assert opt[0,18]==.01
    assert len(d.select(rows[:0],np.zeros(5),lambda _:True))==0


def test_early_drive_score():
    result = drive_score.report()
    assert result==d._read(d.ROOT/'results.json')
    assert result['recovered']==[8,16] and not result['advance']
    assert len(result['rows'])==8 and result['rows'][-1]['attempts']==0
    assert result['summary']['first']['paired']==1
