"""CL1959. Hindsight witness search, no policy or hardware access."""
from time import process_time
import numpy as np

from . import field_court as c, field_drops as d, field_rates as rates, field_rates_train as parent
from . import field_rates_score as audit, soft_contact_train as train


def bounded(request, first):
    n, steps, _ = request.shape
    commands = np.zeros((n, steps, 5))
    x = np.zeros((n, 3))
    v = x.copy()
    for j, u in enumerate(request.transpose(1,0,2)):
        v = rates.bound(u, x, v)
        v[j<first] = 0.
        x += v
        commands[:, j, 1:4] = x
    return commands


def value(dense):
    data = dense.reshape(len(dense), -1, 26)
    ids, t = np.nonzero(data[:, :, c.CLOSING] > 0)
    hit = data[ids, t]
    number = hit[:, c.NUMBER].astype(int)
    height = hit[:,17].clip(0.)**2/(2*9.81)
    v = np.clip((height-.020)/.030, 0., 1.) * np.clip(hit[:, c.LIFT]/.075, 0., 1.)
    reward = .2*(height/.05).clip(.0,1.2)+.15*(hit[:, c.LIFT]/.26).clip(0.,1.2)+v
    levels = np.zeros((2, len(data), dense.shape[1]+1))
    levels[0, ids, number] = reward
    levels[1, ids, number] = v
    std = levels[0, :, 2:6]
    past = levels[1, :, 2:5]
    std[:, 1:] *= np.cumprod(.12+.88*past, axis=1)
    return std.sum(axis=1)


def repeat(drops, requested):
    # Reissue in responsive simulation with the active optically defined window.
    world = c.Court(drops.params)
    side = d.Side(drops, world.start)
    records = []
    last = np.zeros_like(requested[:,0])
    for t, u in enumerate(requested.transpose(1,0,2)):
        _, _, active = side.read(t)
        last = np.where(active[:, None], u, last)
        state = world.step(last, dense=True)
        records.append((state, last, active.copy()))
        side.record(state)
    dense, cmd, active = (np.stack(x, axis=1) for x in zip(*records))
    extra = world.advance(np.repeat(last[:,None], 15, axis=1))
    rows = audit.measured(dense, cmd, active, extra)
    return cmd, rows


def search(seed=195904, n=48, size=24, epochs=80, steps=32, group="desk"):
    t0 = process_time()
    rng = np.random.default_rng(seed)
    drops = d.draw(rng, n, 60, group)
    _, (_, prior, active, *_) = parent.play(drops, np.load(train.PARENT)["weights"], trace=True)
    ix = np.tile(np.arange(n), size)
    first = active.argmax(axis=1)
    initial = np.diff(prior[:, :steps, 1:4], axis=1, prepend=0.)
    request = np.broadcast_to(initial,(size,*initial.shape)).copy()
    for epoch in range(epochs):
        # Retain four exact elites. Mutate one or all axes, including time shifts.
        if epoch:
            request = np.tile(best, (size//4,1,1,1))
        p = request[4:]
        noise = rng.normal(size=p.shape)
        noise[:, :, 1:] += noise[:, :, :-1]
        unif = rng.uniform(size=p.shape[:2]+(1,1))
        mask = rng.uniform(size=p.shape[:2]+(1,3)) < .66
        p += noise * mask * (unif**2*6.+.5)
        if epoch%4==0:
            p[-3:] = rng.uniform(-14.,14.,p[-3:].shape)
        u = bounded(request.reshape(-1,steps,3), first[ix])
        scores = value(c.Court(drops.params[ix]).advance(u,dense=True)).reshape(size,n)
        choice = np.argsort(-scores,axis=0)[:4]
        best = np.diff(u.reshape(size,n,steps,5)[choice,np.arange(n),:,1:4],axis=2,prepend=0.)
        if epoch%10==0 or epoch==epochs-1:
            print(epoch, scores.max(axis=0).mean(), process_time()-t0, flush=True)
    extended = np.pad(best[0], ((0,0),(0,60-steps),(0,0)))
    cmd, rows = repeat(drops, bounded(extended, first))
    summary = audit.summary(rows)
    _, baseline = repeat(drops, prior)
    print("hindsight",summary["runs"],summary["strict"],"parent",audit.summary(baseline)["runs"])
    return dict(commands=cmd, active=active, prior=prior, seed=seed, size=size, n=n,
                steps=steps, epochs=epochs, group=group, cpu=process_time()-t0,
                power=np.array([r["power"] for r in rows]),
                parent_power=np.array([r["power"] for r in baseline]))


if __name__ == "__main__":
    with (train.ROOT/"capacity.npz").open("xb") as f:
        np.savez_compressed(f, **search())
