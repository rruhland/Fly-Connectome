"""Reissue the longest fixed clock game with the established native clearance checker."""
from unittest.mock import patch
import numpy as np

from . import tt733_clock_games as G
from .tt4_transfer_trial import _read,_hash


def run():
    s = _read(G.ROOT/'summary.json')
    assert s['protocol']==_hash(G.PLAN)
    i = int(np.argmax(s['result']['scores']))
    with G.M.context(),G.C.context(),G.context():
        f = G.T.path('drive',i)
        assert _hash(f)==s['result']['files'][i]
        # TT613 uses the role "carry" to name its input. This source is fixed.
        with patch.object(G.T,'path',return_value=f):
            G.Q.W.verify(i)


if __name__=='__main__':
    run()
