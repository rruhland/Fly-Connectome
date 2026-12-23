"""CL732. Camera changes exist only in the rendered world."""
from dataclasses import replace
from pathlib import Path
import math
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import exposure_play as play, recorded_motion as shake
from .identity_gap import Identity

ROOT = Path('artifacts/cl732_drift_views')
MODES = ('fast','moved','roll','slow')
original_rig = play.rig_for


def roll(lens, degrees):
    a=math.radians(degrees)
    u,v,z=lens.axes
    rot=np.asarray([u*math.cos(a)+v*math.sin(a),v*math.cos(a)-u*math.sin(a),z])
    return replace(lens,axes=rot)


class Shift(play.desk.optics.Rig):
    def wrist(self,frame):
        return roll(super().wrist(frame),-8.)

    def table(self):
        return roll(super().table(),6.)


def rig_for(mode,flex):
    if mode not in ('roll','slow'):
        return original_rig(mode,flex)
    assert flex
    rig=Shift(table_at=(.518,-.012,.171),table_aim=(-1.,.03,-.115),table_f=540.,
              wrist_at=(-.008,-.20,.053),wrist_aim=(-.05,1.,.38),wrist_f=254.)
    sensor=play.desk.optics.Sensor()
    if mode=='slow':
        sensor=replace(sensor,age=.060,shutter=.046,gain=.84)
    return rig,sensor


def run(i):
    import cv2
    cv2.setNumThreads(1)
    model=play.desk.residual.fit(play.desk.residual.pairs()[:4],False)
    data=[]
    start=process_time()
    with patch.object(play,'rig_for',rig_for),play.engine('recorded_motion') as engine:
        for seed in range(73201+i,73209,4):
            for mode in MODES:
                row=play.trial(seed,'lead',mode,True,model,shake.exchange(engine,0),gate_type=Identity)
                data.append(row)
                print(seed,mode,len(row['contacts']),flush=True)
    play.save(ROOT/f'part-{i}.json.gz',data)
    print('CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
