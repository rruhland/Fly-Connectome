"""Camera fixture alternatives for the same stationary SO-101 base."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class RigChange:
    # Outside center relative to the nominal paddle center (metres).
    outside: tuple
    vertical_fov: float
    wrist_mm: tuple = (0,0,0)
    wrist_deg: tuple = (0,0,0)
    zoom: float = 1.
    registered: bool = True
    use: str = 'both'


RIGS = {
    'left': RigChange((-.53,-.35,.44), 52.),
    'right': RigChange((.55,-.37,.50), 59.),
    'high': RigChange((-.24,-.38,.74), 47.),
    'shifted': RigChange((.42,-.46,.42), 54., (6,-4,3), (7,-9,5), 1.12),
    'slip': RigChange((-.53,-.35,.44), 52., (2,-2,0), (2,-3,1), registered=False),
    'outside': RigChange((-.53,-.35,.44), 52., use='outside'),
    'wrist': RigChange((-.53,-.35,.44), 52., use='wrist'),
}


def configure(world,change):
    import mujoco
    from scripts.experimental.tt24_bounce import _camera_axes
    from scripts.experimental.tt29_vision import Rig,matrix
    from scripts.experimental.tt1060_bounce_world import CENTER
    m = world.arena.model
    outer = m.camera('tt19_left')
    outer.pos[:] = CENTER+change.outside
    outer.fovy[0] = change.vertical_fov
    axes = _camera_axes(outer.pos,CENTER+[0.,0.,.13])
    mujoco.mju_mat2Quat(outer.quat,np.ascontiguousarray(axes).ravel())
    wrist = m.camera('tt19_wrist')
    R = matrix(wrist.quat)
    wrist.pos[:] += R@(np.array(change.wrist_mm)*.001)
    new = R@Rotation.from_euler('xyz',change.wrist_deg,degrees=True).as_matrix()
    mujoco.mju_mat2Quat(wrist.quat,new.ravel())
    wrist.fovy[0] *= change.zoom
    registered = Rig.from_arena(world.arena)
    world._lenses = {'left':registered.fixed['left']}
    if change.registered:
        world._wrist = registered.wrist
    world.enabled = change.use
