"""CL557. Read-only stationary calibration diagnostic. No action or device interface."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from . import plane_check as plane

ROOT = Path('artifacts/cl557_grid_pose')
XY = np.array([(i,j) for j in range(-4,5) for i in range(-4,5)])*.011
DOTS = np.column_stack((XY,np.zeros(len(XY))))
CORNERS = [0,8,80,72]


def template():
    # True size, independent of any screen dimensions.
    circles = ''.join(f'<circle cx="{50+i}" cy="{50+j}" r="3"/>\n'
                      for j in range(-44,45,11) for i in range(-44,45,11))
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm" viewBox="0 0 100 100">\n'
            '<rect width="100" height="100" fill="white"/>\n'+circles+'</svg>\n')


def approximate(corners):
    uv = np.asarray(corners,float)
    if uv.shape!=(4,2) or not np.isfinite(uv).all() or (uv<0).any() or (uv>=[640,480]).any():
        raise ValueError('Expected four corner dot centers in perimeter order')
    edge = np.roll(uv,-1,axis=0)-uv
    a,b = edge.T
    turn = a*np.roll(b,-1)-b*np.roll(a,-1)
    if not ((turn>0).all() or (turn<0).all()):
        raise ValueError('Crossed or degenerate corners')
    src = np.column_stack((XY,np.ones(len(XY))))
    M = np.zeros((8,8))
    M[::2,:3] = M[1::2,3:6] = src[CORNERS]
    M[:,6:] = (-uv[:,:,None]*XY[CORNERS,None]).reshape(-1,2)
    xy = src@np.r_[np.linalg.solve(M,uv.ravel()),1.].reshape(3,3).T
    pts = xy[:,:2]/xy[:,2:]
    if np.min(cKDTree(pts).query(pts,2)[0][:,1])<3.5:
        raise ValueError('Insufficient image resolution')
    return pts


def centers(gray,points):
    if gray.shape!=(480,640) or gray.dtype!=np.uint8:
        raise ValueError('Expected rectified 640 by 480 uint8 grayscale')
    lo = np.floor(points.min(0)-6).astype(int)
    hi = np.ceil(points.max(0)+6).astype(int)
    if (lo<0).any() or (hi>=[640,480]).any():
        raise ValueError('Cropped target')
    i,j = np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
    xy = np.column_stack((j.ravel(),i.ravel()))
    y = gray[i,j].ravel().astype(float)
    for _ in range(4):
        dist,ix = cKDTree(points).query(xy)
        radius = .52*np.median(cKDTree(points).query(points,2)[0][:,1])
        inside = dist<=radius
        black,white = np.percentile(y[inside],[5,96])
        contrast = white-black
        if contrast<65:
            raise ValueError('Insufficient contrast')
        weight = np.clip((white-y)/contrast-.08,0.,1.)*inside
        total = np.bincount(ix,weight,minlength=len(points))
        if not np.all(total>1.5) or total.max()>3.*total.min():
            raise ValueError('Missing or obscured dot')
        points = np.column_stack([np.bincount(ix,weight*a)/total for a in xy.T])
    return points


def measure(camera,gray,corners,arm,q):
    if np.shape(q)!=(5,) or not np.isfinite(q).all():
        raise ValueError('Expected five joint angles')
    uv = centers(gray,approximate(corners))
    rays = camera.ray(uv)
    if rays[:,2].max()>-.15:
        raise ValueError('Need downward view')
    p = arm.pose(np.array(q))[0,:3]
    xyz = camera.eye+rays*((p[2]-camera.eye[2])/rays[:,2:])
    u,_,vt = np.linalg.svd(xyz[:,:2].T@XY)
    basis = np.eye(3)
    basis[:2,:2] = u@vt
    basis[2,2] = np.linalg.det(basis[:2,:2])
    x0 = np.r_[Rotation.from_matrix(basis).as_rotvec(),xyz.mean(0)]
    def residual(x):
        return (camera.project(Rotation.from_rotvec(x[:3]).apply(DOTS)+x[3:])[:,:2]-uv).ravel()
    result = least_squares(residual,x0,method='lm')
    rms = float(np.sqrt(np.mean(result.fun**2)))
    normal = Rotation.from_rotvec(result.x[:3]).apply([0.,0.,np.sign(basis[2,2])])
    if (not result.success or rms>.35 or abs(result.fun).max()>1. or normal[2]<.98
            or np.linalg.norm(result.x[3:]-p)>.045):
        raise ValueError('Inconsistent surface or observations')
    return dict(roll_deg=plane.angle(arm,q,normal),rms_px=rms,
                tilt_deg=float(np.rad2deg(np.arccos(np.clip(normal[2],0.,1.)))))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    folder = cli.parse_args().folder
    d = json.loads((folder/'grid.json').read_text())
    image = np.load(folder/'gray.npy',allow_pickle=False)
    a = measure(plane.camera_replay.lens(d['outside']),image,d['corners'],plane.snapshot_replay.restore().arm,d['q'])
    print(json.dumps(a,allow_nan=False))
