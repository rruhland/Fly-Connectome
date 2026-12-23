import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.continual.bounce_clip import review_clip


def test_review_clock_alignment_and_missing_observation(tmp_path):
    path = tmp_path/"a.zip"
    with ZipFile(path,"w") as z:
        z.writestr("frame.jpg",b"hello")
        z.writestr("frames.json",json.dumps(dict(active=1.,wrist=[],
                      table=[dict(stamp=.95,key="frame.jpg")])))
    q = np.zeros(5)
    row = dict(sampled=1.,q=q,ref=q+.01,ack=1.011,issued=q+.02,wrote=True)
    record = dict(active=1.,exchanges=[row,dict(row,sampled=1.03,ack=1.04,wrote=False)],
                  terminal_feedback=dict(sampled=1.06,q=q+.002),speed_deg_s=100,
                  samples=[dict(stamp=.95,sampled=1.)],marks=[[None,None,[12,14,10]]],
                  wrist_relay=dict(holds=[1.03]),summary=dict(end="Optical stream expired"))
    arm = SimpleNamespace(pose=lambda axes:axes)
    clip = review_clip(path,record,arm)
    assert clip["table"]==[[-50.,"aGVsbG8="]] and clip["wrist"]==[]
    assert clip["marks"]==[[0.,-50.,False,True,False]]
    assert clip["stop"]==60. and clip["events"]==[[30.,"Holding target"]]
    assert len(clip["goal"])==2 and clip["goal"][1][:2]==[11.,10.]
    assert clip["feedback"][-1][:2]==[60.,2.]
    with pytest.raises(ValueError,match="different trigger"):
        review_clip(path,dict(record,active=2.),arm)
