"""CL556. File-only pose check from nine manually surveyed image points."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from . import camera_replay, snapshot_replay, mount_view

DOTS = np.asarray([(x,y,0.) for y in (-.032,0.,.032) for x in (-.032,0.,.032)])


def fit(camera,uv):
    uv = np.asarray(uv,float)
    if (uv.shape!=(9,2) or not np.isfinite(uv).all() or (uv<0).any()
            or (uv>=[camera.width,camera.height]).any()):
        raise ValueError('Expected nine image points in row order')
    rays = (uv-camera.center)/camera.focal
    plane = np.column_stack((DOTS[:,:2],np.ones(9)))
    # Homography only initializes a rigid metric fit.
    A = np.zeros((18,9))
    A[0::2,:3] = A[1::2,3:6] = plane
    A[:,6:] = (-rays[:,:,None]*plane[:,None]).reshape(-1,3)
    _,s,vt = np.linalg.svd(A,full_matrices=False)
    if s[-2]<1.e-6 or np.min(np.linalg.norm(np.diff(uv.reshape(3,3,2),axis=1),axis=2))<5:
        raise ValueError('Degenerate grid')
    H = vt[-1].reshape(3,3)
    H *= np.sign(H[2,2])/np.mean(np.linalg.norm(H[:,:2],axis=0))
    world = camera.rotation.T@H
    u,_,vt = np.linalg.svd(world[:,:2],full_matrices=False)
    axes = u@vt
    basis = np.column_stack((axes,np.cross(*axes.T)))
    x0 = np.r_[Rotation.from_matrix(basis).as_rotvec(),camera.eye+world[:,2]]
    def errors(p):
        xyz = Rotation.from_rotvec(p[:3]).apply(DOTS)+p[3:]
        return (camera.project(xyz)[:,:2]-uv).ravel()
    solution = least_squares(errors,x0,method='lm')
    R = Rotation.from_rotvec(solution.x[:3])
    z = camera.project(R.apply(DOTS)+solution.x[3:])[:,2]
    rms = float(np.sqrt(np.mean(solution.fun**2)))
    if not solution.success or np.min(z)<=0 or rms>2:
        raise ValueError('Inconsistent grid')
    normal = R.apply([0.,0.,1.])
    return normal*np.sign(normal[2]),rms


def angle(arm,q,n):
    if np.shape(q)!=(5,) or not np.isfinite(q).all():
        raise ValueError('Expected five joint angles')
    q = np.array(q)
    dirs = arm.pose(q+np.array([-1.,0.,1.])[:,None]*np.eye(5)[4]*np.pi/180)[:,3:]
    dirs *= np.sign(dirs[:,2:3])
    tangent = dirs[2]-dirs[0]
    tangent /= np.linalg.norm(tangent)
    return float(np.rad2deg(np.arctan2(n@tangent,n@dirs[1])))


def check(source):
    lens = camera_replay.lens(source['outside'])
    normal,rms = fit(lens,source['pixels'])
    if normal[2]<.95:
        raise ValueError('Target far from horizontal')
    roll = angle(snapshot_replay.restore().arm,source['q'],normal)
    return dict(equivalent_roll_deg=roll,corner_rms_px=rms,
                tilt_from_horizontal_deg=float(np.rad2deg(np.arccos(np.clip(normal[2],0.,1.)))))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('survey',type=Path)
    print(json.dumps(check(json.loads(cli.parse_args().survey.read_text())),allow_nan=False))
