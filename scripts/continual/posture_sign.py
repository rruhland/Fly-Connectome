"""CL613. Convert ball side to base direction through an optical arm map."""
from pathlib import Path
import numpy as np
from scripts.experimental import tt1065_rotary_transfer as rotary
from . import branch_posture as teacher

ROOT = Path('artifacts/cl613_posture_sign')


def offsets(arm):
    def centre(positive,extended):
        q = [teacher.posture([positive,extended,roll],'three',None) for roll in (False,True)]
        return float(arm.pose(np.stack(q))[:,0].mean())
    return [centre(True,e)-centre(False,e) for e in (False,True)]


def pan(displacement, lateral, extended):
    if not np.isfinite(lateral) or abs(displacement[int(extended)])<1.e-6:
        raise ValueError('Undefined lateral direction')
    return bool((lateral>0)==(displacement[int(extended)]>0))
