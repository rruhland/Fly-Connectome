"""CL1548. Public forecast, encoder and reference geometry at one face crossing."""
from pathlib import Path
import numpy as np

from . import signed_response as prior

ROOT = Path('artifacts/cl1548_blade_error')
LEAD = 12
WIDTH = 4
RADIUS = .076
GAP = .026


def start(f):
    return round(60*f[2])-LEAD


def forecast(f, times):
    t = np.asarray(times)[:, None]/60.-f[2]
    velocity = np.array(f[3:6])
    accel = -.13*np.linalg.norm(velocity)*velocity-[0.,0.,9.81]
    return [f[0], -1.53, f[1]]+t*(velocity+.5*t*accel)


def faces(q, pose, shift):
    y = pose(q.reshape(-1, 5)).reshape(*q.shape[:-1], 6)
    return y[..., :3]+shift, y[..., 3:]*np.sign(y[..., 4:5])


def transverse(x, normal):
    return x-(x*normal).sum(-1,keepdims=True)*normal


def interpolate(a, index):
    i = int(np.floor(index))
    return a[..., i, :]+(index-i)*(a[..., i+1, :]-a[..., i, :])


def crossing(ball, center, normal, times):
    """No interpolation across missing readings. Return index relative to this block."""
    gap = ((ball-center)*normal).sum(-1)-GAP
    pairs = (gap[:-1]>=0.) & (gap[1:]<0.) & (np.diff(times)==1)
    ii = np.flatnonzero(pairs)
    if not len(ii):
        return None
    i = ii[0]
    at = float(i+gap[i]/(gap[i]-gap[i+1]))
    miss = interpolate(transverse(ball-center,normal),at)
    return dict(index=at, read=float(times[i]+at-i), mm=float(1000*np.linalg.norm(miss)),
                vector=miss.tolist())


def observed(obs, f, pose, shift):
    """Signed decomposition at the camera crossing. For grading only."""
    k = round(f[2]*60)
    times = np.array([i for i in range(k-3,k+5) if i<len(obs) and obs[i][1] is not None])
    if len(times)<2:
        return None
    ball = np.array([obs[i][1][:3] for i in times])
    center,n = faces(np.array([obs[i][2][:5] for i in times]),pose,shift)
    ref,_ = faces(np.array([obs[i][3][:5] for i in times]),pose,shift)
    cut = crossing(ball,center,n,times)
    if cut is None:
        return None
    pred = forecast(f,times)
    diff = np.stack((ball-pred,pred-ref,ref-center))
    vector = 1000*interpolate(transverse(diff,n),cut['index'])
    np.testing.assert_allclose(vector.sum(0),1000*np.array(cut['vector']),atol=1.e-8)
    unit = np.asarray(cut['vector'])/max(1.e-12,cut['mm']/1000)
    along = vector@unit
    cut.update(vector_mm=vector.tolist(),norm_mm=np.linalg.norm(vector,axis=1).tolist(),
               along_mm=along.tolist(),forecast_only_mm=float(np.linalg.norm(vector[1:].sum(0))))
    return cut


def projected(q, f, pose, shift):
    """The local window begins at start(f), with up to LEAD+WIDTH intervals."""
    times = np.arange(LEAD-WIDTH,len(q))+start(f)
    center,n = faces(q[LEAD-WIDTH:],pose,shift)
    cut = crossing(forecast(f,times),center,n,times)
    if cut is not None:
        cut['index'] += LEAD-WIDTH
    return cut


def predict(response, prefix, ref, rates, limits):
    levels = prior.references(ref, rates, limits)
    return response.predict(prefix,levels[:,1:])
