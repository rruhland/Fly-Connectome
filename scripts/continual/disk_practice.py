"""CL897. Approximate pinhole disk simulator for offline appearance practice."""
from pathlib import Path
import numpy as np

ROOT = Path('artifacts/cl897_disk_practice')
MODES = ('vertical', 'parallel')


def conic(pos, normal, focal, radius):
    """Ellipse from the dual conic of an oriented disk in camera coordinates."""
    dim = np.expand_dims
    M = pos[:, :, None]*pos[:, None, :]-radius[:, None, None]**2*(
        np.eye(3)-normal[:, :, None]*normal[:, None, :])
    M /= M[:, 2:3, 2:3]
    c = M[:, :2, 2]
    shape = c[:, :, None]*c[:, None, :]-M[:, :2, :2]
    eig, vec = np.linalg.eigh(shape)
    axes = np.sqrt(np.maximum(eig, 0.))*dim(focal, 1)
    u, v = vec[:, :, -1].T
    angle = np.degrees(np.arctan(v/u))
    return np.column_stack((c*focal[:, None]+[319.5, 239.5], angle, axes))


def rotation(rad):
    c, s = np.cos(rad), np.sin(rad)
    a, b = np.ones_like(c), np.zeros_like(c)
    return np.array([[a,b,b], [b,c,s], [b,-s,c]]).transpose(2,0,1)


def unit(x):
    return x/np.linalg.norm(x, axis=1, keepdims=True)


def transform(r, x):
    return np.einsum('nij,nj->ni', r, x)


def synthesize(n, holds, narrow):
    rng = np.random.default_rng(897)
    def noise(width):
        return rng.uniform(-width, width, n)
    d = .45 if narrow else 1.
    eye = np.column_stack((.515+d*noise(.125), d*noise(.06), .164+d*noise(.035)))
    f = 535.+d*noise(65.)
    forward = unit(np.column_stack((-np.ones(n), -eye[:, 1]/eye[:, 0]+d*noise(.065),
                                    -.11+d*noise(.065))))
    x = unit(np.cross(forward, [0., 0., 1.]))
    y = np.cross(forward, x)
    roll = np.radians(d*noise(24.))[:, None]
    camera = np.stack([np.cos(roll)*x+np.sin(roll)*y,
                       np.cos(roll)*y-np.sin(roll)*x, forward], axis=1)
    angle = noise(4.)
    tilt = rotation(np.radians(angle))
    offset = d*np.column_stack((noise(.002), noise(.016), noise(.006)))
    offset += (rng.random(n) < .7)[:, None]*.092*(tilt[:, :, 1]-[0., 1., 0.])
    radius = .076+noise(.001)
    h = .006+noise(.0008)
    features = {}
    for mode, poses in holds.items():
        readings = []
        for j, pose in enumerate(poses):
            base = np.subtract(pose['position'], poses[0]['position'])
            pitch = sum(pose['q'][1:4])*360/4096
            body = rotation(np.radians(np.full(n, pitch)+(noise(.06) if j else 0.)))
            normal = transform(body, tilt[:, :, 2])
            center = base+transform(body, offset)+h[:, None]*normal
            if j:
                center += rng.normal(0., [.00001, .00007, .00015], (n, 3))
            image = conic(transform(camera, center-eye), transform(camera, normal), f, radius)
            image += rng.normal(0., [.105, .105, .11, .09, .13], (n, 5))
            readings.append(image)
        features[mode] = np.stack(readings, axis=1)
    return features, angle


def relative(images, passive=False):
    """Center and orient the measurements in the resting face's image frame."""
    x, y, angle, minor, major = images[:, 0].T
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    def axes(u, v):
        return (c*u+s*v)/major, (c*v-s*u)/major
    inputs = [*axes(x-319.5, y-239.5), minor/major, major]
    if passive:
        inputs.append(angle)
    else:
        delta = images[:, 2]-images[:, 1]
        inputs.extend([*axes(*delta[:, :2].T), delta[:, 2], delta[:, 3]/major, delta[:, 4]/major])
    return np.column_stack(inputs)


def basis(z):
    i, j = np.triu_indices(z.shape[1])
    return np.column_stack([z, z[:, i]*z[:, j]])


def train(x, y):
    center, scale = x.mean(0), np.maximum(x.std(0), 1.e-6)
    a = basis((x-center)/scale)
    mean = float(y.mean())
    w = np.linalg.solve(a.T@a+len(x)*.005*np.eye(a.shape[1]), a.T@(y-mean))
    return dict(center=center.tolist(), scale=scale.tolist(), weights=w.tolist(), mean=mean)


def predict(fit, x):
    a = basis((x-fit['center'])/fit['scale'])
    return a@fit['weights']+fit['mean']
