"""CL1978. Practice only, with contact-based training reward and delayed marks."""
from dataclasses import replace
from time import process_time
import sys

import numpy as np

from . import desk_physics as study, desk_physics_motor as motor
from .desk_physics import audit, court, drops, ROOT


def project(samples):
    def right(pos):
        far = .49-pos[..., 0]-.079*(pos[..., 2]-.152)
        return 565.*(pos[..., 1]+.043)/np.maximum(.025, far)
    return right(samples[..., court.BALL])-right(samples[..., court.FACE])


class Side(drops.Side):
    """Pair the lateral image coordinate with the existing side measurement."""
    def __init__(self, group, start, errors):
        super().__init__(group, start)
        self.lateral = np.repeat(project(start)[:, None], 61, axis=1)
        self.errors = errors
        self.offset = np.round(self.lateral[:, 0])*self.scale
        self.drift = np.zeros(len(start))

    def read(self, t):
        interval = self.since+1
        h, v, active = super().read(t)
        visible = self.since == 0
        x = np.round(self.lateral[self.lanes, 60-self.delay]+self.errors[:, t])*self.scale
        self.drift = np.where(visible, (x-self.offset)*30./interval, self.drift)
        self.offset = np.where(visible, x, self.offset)
        return h, v, active, self.offset, self.drift, visible

    def record(self, dense):
        super().record(dense)
        self.lateral[:, :41] = self.lateral[:, 20:]
        self.lateral[:, 41:] = project(dense[:, [0, 1, 2, 3, *range(5, 20), 21]])


def play(group, errors, w, mode, trace=False):
    """Only the local public arrays in motor.action are available to the motor."""
    n, total = group.errors.shape
    world = court.Court(group.params)
    side = Side(group, world.start, errors)
    memory = motor.Drift(n, mode)
    prev_q = np.zeros((n, 3))
    sample = world.start
    ref = np.zeros((n, 3))
    rate = ref.copy()
    cmd = np.zeros((n, 5))
    strength = np.ones(n)
    reward = np.zeros(n)
    carry = np.zeros((n, 3))
    age = carry.copy()
    dv = carry.copy()
    dq = carry.copy()
    logs = []
    for t in range(total):
        gap, speed, on, x, vx, visible = side.read(t)
        q = np.rint(sample[:, 2:5])
        drift = memory.read(x, vx, visible & on)
        step = motor.action(w, ref, rate, q, q-prev_q, gap, speed, drift)
        prev_q = q
        step[~on] = 0.
        reward -= .00010*np.sum((step-rate)**2, axis=1)+.000015*np.sum(step**2, axis=1)
        rate = step
        ref = ref+step
        cmd[:, 1:4] = ref
        samples = world.step(cmd, dense=True)
        side.record(samples)
        if trace:
            logs.append((samples, cmd.copy(), on.copy()))
        motion = samples[:, -1, 2:5]-sample[:, 2:5]
        sample = samples[:, -1]
        rapid = abs(motion) > .03/(30.*court.STEP)
        turns = rapid & (carry*motion < 0.) & (age < 3)
        carry = np.where(rapid, motion, carry)
        age = np.where(rapid, 0, age+1)
        accel = motion-dq
        reward -= .00030*np.sum((accel-dv)**2, axis=1) + .016*turns.sum(axis=1)
        dq, dv = motion, accel
        # Hindsight reward only. Smooth proxies during population search.
        i, j = np.nonzero((samples[:, :, court.CLOSING] > 0) &
                          (samples[:, :, court.NUMBER] > 1) & on[:, None])
        if len(i):
            hit = samples[i, j]
            rise = np.maximum(hit[:, 17], 0.)**2/(2*9.81)
            lift = hit[:, court.LIFT]
            power = np.clip((lift-.02)/.070, 0., 1.)*np.clip((rise-.030)/.026, 0., 1.)
            energy = np.clip(rise/.07, 0., 1.)
            center = np.clip(1.-(hit[:, court.RADIUS]/.076)**2, 0., 1.)
            gain = 1.8*power+.42*energy+.27*center+.18*np.clip(lift/.20, 0., 1.)
            reward[i] += strength[i]*gain
            strength[i] *= .20+.80*power
    if not trace:
        return reward
    dense, u, active = (np.stack(a, axis=1) for a in zip(*logs))
    extra = world.advance(np.repeat(u[:, -1:], 15, axis=1))
    return audit.measured(dense, u, active, extra)


def material(group, name):
    if name == "mixed":
        a = group.params.copy()
        a[::2, 109] += .12
    else:
        a = study.modify(group.params, name)
    return replace(group, params=a)


def practice(name, mode, seed=197802, epochs=160, count=24, size=24, steps=42):
    t0 = process_time()
    rng = np.random.default_rng(seed)
    prior = motor.extend(study.weights("broad"))
    search = audit.train.Population(prior, rng, sigma=1.05, size=size)
    history = []
    for epoch in range(epochs):
        group = material(drops.draw(rng, count, steps, "desk"), name)
        errors = np.tile(rng.normal(0., 1.4, group.errors.shape), (size+1, 1))
        w = np.vstack((search.mean, search.proposals()))
        score = play(group.repeat(size+1), errors, np.repeat(w, count, axis=0), mode)
        score = score.reshape(-1, count)
        value = .88*score.mean(axis=1)+.12*np.quantile(score, .25, axis=1)
        history.append([epoch, value[0], value[1:].mean(), value.max(), search.scale])
        search.update(value[1:])
        if epoch % 40 == 0 or epoch == epochs-1:
            print(name, mode, epoch, np.round(history[-1][1:], 3), round(process_time()-t0, 2),
                  flush=True)
    return dict(weights=search.mean, history=history, seed=seed, group=name, mode=mode,
                cpu=process_time()-t0, count=count, size=size, steps=steps)


def save(name, mode):
    path = ROOT/f"{name}_{mode}.npz"
    if path.exists():
        raise FileExistsError(path)
    result = practice(name, mode)
    with path.open("xb") as out:
        np.savez_compressed(out, **result)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        save(*tag.split("_"))
