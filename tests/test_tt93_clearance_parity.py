import mujoco
import numpy as np

from scripts.experimental import tt93_clearance_parity as speed
from scripts.experimental import tt93_live_course as live
from scripts.experimental import tt93_minimum_parity as minimum
from scripts.experimental.tt37_opponent_audit import CourtClearance


def test_inflated_box_prefilter_leaves_touching_signed_distances_unchanged():
    model=mujoco.MjModel.from_xml_string('''
        <mujoco><worldbody>
          <geom name="table" type="box" size=".3 .4 .03"/>
          <geom name="net" type="box" pos=".82 .1 .12" size=".15 .01 .12" euler="0 0 20"/>
          <body pos=".2 .1 .3">
            <freejoint/>
            <geom name="rival_racket" type="cylinder" size=".06 .008" euler="0 24 0" mass=".06"/>
          </body>
        </worldbody></mujoco>
    ''')
    state=mujoco.MjData(model)
    mujoco.mj_forward(model,state)
    original=CourtClearance(model,articulated=False)
    faster=speed.BoxCourt(model,articulated=False)
    nearest=minimum.NearestCourt(model,articulated=False)
    assert faster.box.valid.all()
    nonempty=False
    for h in np.linspace(.014,.20,27):
        state.qpos[2]=h
        reference=list(original.distances(state,horizon=.025))
        checked=list(faster.distances(state,horizon=.025))
        assert reference==checked
        assert min(reference,key=lambda r:r[2],default=None)==next(nearest.distances(state,horizon=.025),None)
        nonempty|=bool(reference)
    assert nonempty and faster.tested<faster.unpruned


def test_unchanged_fixed_24_release_schedule_and_each_latest_memory():
    receipt=live.custody()
    assert len(set(receipt['release_ids']))==24
    assert receipt['checked_law_prefix']==512
    assert receipt['arms']['stereo']['rows']>=3
    assert receipt['arms']['fused']['rows']>=4
