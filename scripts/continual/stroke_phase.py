"""CL1935. Retiming an ordinary ongoing stroke from its public motion."""
import numpy as np

from . import after_bounce as previous

STEPS = np.array([0., -.25, .25, -.75, .75, -1.5, 1.5])
ROLES = ('base', 'learned', 'opposite', 'raw', 'centered', 'no_encoder', 'wrong')
TRACK = previous.tracking


def renewed(track):
    """First fresh velocity after a visible rising pair. Stop at that packet."""
    history = []
    for x in track:
        history.append(x)
        if len(history) <= 6:
            continue
        if (pair := previous.sight(history)) is None:
            continue
        k = pair[0]
        if len(history) == k+1:
            continue
        if x is None or x[4] >= -.85 or x[1] <= -1.34 or len(history) > k+5:
            return None
        v = np.asarray(history[-2][3:])
        propagated = v*(1.-.13*np.linalg.norm(v)/60.)-np.array([0., 0., 9.81/60.])
        if np.linalg.norm(x[3:]-propagated) <= .001:
            continue
        try:
            f = previous.arrival_clock.flight(x, True)[0]
        except ValueError:
            return None
        j = len(history)-1
        f[2] += j/60.
        return j, f
    return None


def pose_at(f, tick):
    z = np.zeros((1, 12))
    z[0, 10] = (tick-60.*f[2])/6.
    p, v, _ = TRACK.flight.target(f, z)
    return p[0], v[0]


def observe(arm, shift, weights, limits, tape, f, clock, sample, q, ref):
    k, seen = sample
    if min(clock, 60.*seen[2])-k < 6 or k < TRACK.TAPS or clock >= len(tape)-1:
        return None
    refs = TRACK.references(ref, tape, limits)
    path = TRACK.prediction(refs, weights)
    actual = np.asarray(q)[:5]
    vel = .5*(path[k+1]-path[k-1])
    progress = np.clip((actual-path[k])@vel/(.0004+vel@vel), -1., 1.)
    hit, drive = TRACK.interpolate(path, clock)
    blade, next_pose = arm.pose(np.stack([hit, hit+drive*.01]))
    v = (next_pose-blade)*6000
    normal = blade[3:]*np.sign(blade[4])
    old, _ = pose_at(f, clock)
    new, incoming = pose_at(seen, clock)
    if normal@incoming >= -.85:
        return None
    # Positive when the ball is late or the arm is already ahead.
    delay = -60.*float(normal@(new-old))/float(normal@incoming)
    measured = delay+.35*progress
    offset = new-blade[:3]-shift
    tangent = offset-normal*(normal@offset)
    context = np.clip(np.r_[(f-previous.CENTER)/previous.SPREAD,
                            (clock-k-12.)/6., (clock-f[2]*60)/4.,
                            normal[[0, 2]]/.5, v[:3]/1.5], -3., 3.)
    optical = np.r_[delay/.6, (new-old)/.04, tangent/.05, (seen[3:]-f[3:])/.35,
                    v[3:]/4., progress/.4, measured/.6]
    return dict(k=k, clock=float(clock), delay=float(delay), progress=float(progress),
                measured=float(measured), context=context.tolist(),
                optical=np.clip(optical, -3., 3.).tolist())


def shift_tape(tape, k, clock, amount):
    if not amount:
        return tape
    # Change the speed of approach, preserve the speed of the terminal drive.
    span = max(4., min(10., clock-k-4.))
    t = np.arange(k, len(tape)+1)
    u = np.clip((t-k)/span, 0., 1.)
    phase = np.clip(t-amount*u*u*(3.-2.*u), 0., len(tape))
    i = np.minimum(phase.astype(int), len(tape)-1)
    cumulative = np.vstack((np.zeros(5), np.cumsum(tape, axis=0)))
    joined = cumulative[i]+(phase-i)[:, None]*tape[i]
    return np.vstack((tape[:k], np.clip(np.diff(joined, axis=0), -.8, .8)))


def closest(d):
    return int(np.argmin(np.abs(STEPS-d)))


class Model:
    """Kernel readout of added award over the identical ordinary movement."""
    def __init__(self, rows):
        eligible = [r for r in rows if r['obs'] is not None]
        x = np.asarray([r['obs']['context'] for r in eligible])
        optical = np.asarray([r['obs']['optical'] for r in eligible])
        y = np.asarray([r['wins'] for r in eligible], float)
        value = .6*y[:, 0]+.4*y.mean(axis=1)
        success = y[:, 0, 0] == 1
        self.good = x[success]
        self.timing = np.asarray([r['obs']['measured'] for r in eligible])[success]
        self.x = np.column_stack((x*.6, optical))
        d = np.sum((self.x[:, None]-self.x[None, :])**2, axis=-1)
        gram = np.exp(-d/20.)+.16*np.eye(len(d))
        advantage = value-value[:, :1]
        self.coef = np.linalg.solve(gram, np.column_stack((advantage, np.roll(advantage, 19, axis=0))))

    def decide(self, observation):
        if observation is None:
            return dict.fromkeys(ROLES, 0), None
        x = np.asarray(observation['context'])
        z = np.asarray(observation['optical'])
        d = np.sum((self.good-x)**2, axis=1)
        w = np.exp(-.25*(d-d.min()))
        bias = float(w@self.timing/(1.+w.sum()))
        centered = observation['measured']-bias

        def predict(opt):
            diff = self.x-np.r_[x*.6, opt]
            return np.exp(-np.sum(diff**2, axis=1)/20.) @ self.coef

        def pick(u):
            # Resist isolated, weak advantages, particularly for large shifts.
            value = u-.025*np.abs(STEPS)
            return int(np.argmax(value)) if value.max() > .045 else 0
        learned, wrong = np.split(predict(z), 2)
        blind = z.copy()
        blind[-2:] = (0., blind[0])
        primary = pick(learned)
        choices = dict(base=0, learned=primary, opposite=closest(-STEPS[primary]),
                       raw=closest(observation['delay']), centered=closest(centered),
                       no_encoder=pick(predict(blind)[:len(STEPS)]), wrong=pick(wrong))
        return choices, dict(advantage=learned.tolist(), bias=bias, centered=centered)
