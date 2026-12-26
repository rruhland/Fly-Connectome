"""CL1586. Infer a sub-frame reversal from available side marks and encoder lift."""
import numpy as np

GRAVITY = .00981  # mm / ms squared
OFFSETS = np.arange(-24., 25., 2.)
LAG = 40.


def interval(time, height, samples, lift, target):
    """Return image-low interval under each face-height assumption, in ms.

    Time is relative to the exposure of the lowest mark. Lift and target are
    activation-relative changes. The two velocity parameters are relative to
    a tangent at impact, positive on approach and separation respectively.
    """
    dt = time[None, :]-OFFSETS[:, None]
    z = np.interp(time, samples, lift)
    h = np.interp(OFFSETS, samples, lift)
    speed = (np.interp(OFFSETS+33., samples, lift)-np.interp(OFFSETS-33., samples, lift))/66.
    corrected = height[None, :]+z-h[:, None]-speed[:, None]*dt+.5*GRAVITY*dt**2
    design = np.stack([np.ones_like(dt), np.maximum(-dt, 0.), np.maximum(dt, 0.)], axis=2)
    prior = np.array([[1./4., 0., 0.], [0., 1./.5, 0.], [0., -.62/.30, 1./.30]])
    x = np.concatenate([design/3., np.broadcast_to(prior, (len(dt), 3, 3))], axis=1)
    y = np.concatenate([corrected/3., np.tile([26./4., 2./.5, 0.], (len(dt), 1))], axis=1)
    xt = x.transpose(0, 2, 1)
    precision = xt@x
    params = np.linalg.solve(precision, xt@y[..., None])
    residual = y-(x@params)[:, :, 0]
    # Complete the Gaussian integral over clearance and the two speeds.
    logp = -.5*((residual**2).sum(axis=1)+np.linalg.slogdet(precision)[1])
    weights = np.exp(logp-logp.max())
    weights /= weights.sum()
    up = params[:, 2, 0]+speed

    def forecast(delta):
        remaining = (up+np.sqrt(np.maximum(0., up**2-2*GRAVITY*delta)))/GRAVITY
        return float(weights@np.maximum(0., OFFSETS+np.maximum(0., remaining)))

    return dict(target=forecast(target-h), equal=forecast(0.),
                offset=float(weights@OFFSETS), speed=float(weights@up))


def infer(marks, readings, *, stamped=False):
    """Pass the side-camera prefix through first rise and the current read.

    Each reading consists of time in ms, measured lift in mm and the target
    selected after that measurement. Ignore the current and any later target.
    """
    if len(marks) < 4 or any(p.frame > p.read+1.e-7 for p in marks):
        return None
    selected = [(i, p) for i, p in enumerate(marks[-5:]) if p.gap is not None]
    if len(selected) < 4 or marks[-1].gap is None or marks[-2].gap is None:
        return None
    at = marks[-1].read
    low = marks[-2].frame-LAG
    times = [p.frame-LAG-low if stamped else (i-min(len(marks), 5)+2)*33.28
             for i, p in selected]
    if any(b <= a for a, b in zip(times, times[1:])) or times[-1]+low > at+1.e-7:
        raise ValueError('Out-of-order or unavailable frame')
    height = np.array([20.*p.gap for _, p in selected])
    prefix = [(t, v) for t, v, _ in readings if t <= at+1.e-7]
    earlier = [u for t, _, u in readings if t < at-1.e-7]
    if not earlier or len(prefix) < 2:
        return None
    samples, lift = np.array(prefix).T
    if np.any(np.diff(samples) <= 0) or not np.isfinite(lift).all():
        raise ValueError('Invalid encoder prefix')
    samples -= low
    result = [interval(np.asarray(times), height, samples, lift*sign, earlier[-1]*sign)
              for sign in (1, 0, -1)]
    full, static, reverse = result
    return dict(full=full['target'], static=static['target'], reverse=reverse['target'],
                equal=full['equal'], offset=full['offset'], speed=full['speed'])
