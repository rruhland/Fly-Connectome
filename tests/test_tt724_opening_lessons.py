import numpy as np

from scripts.experimental import tt724_opening_lessons as T


def test_ceiling_counts_only_once_per_receipt():
    def make(ok):
        return dict(paid=bool(ok[0]), grades=[[0., v, 0.] for v in ok])
    z = T.summary([make([0, 1, 1]), make([1, 0, 1]), make([0, 0, 0])])
    assert z['save'] == 1 and z['mixed'] == 2 and z['ceiling'] == 2
    assert z['legal'] == [1, 1, 2]
    assert not z['advance']
