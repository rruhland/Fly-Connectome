"""CL2054. Matched first-action contrasts and a direct projection."""
import argparse
from time import process_time
import numpy as np

from . import first_drive54 as motor, first_drive54_practice as trial
from .first_drive54_practice import offers, original, GRID, ROOT, GATES, bank, evidence, TICKS


def evaluate(cue, data, body):
    draws = evidence.draws(data)
    commands = original(cue, data)
    records = []
    for ix in np.arange(len(cue)).reshape(-1, 32):
        batch = np.repeat(ix, 28)
        proposals = np.concatenate([commands[ix, None], np.broadcast_to(GRID, (len(ix), 27, 3))], axis=1)
        value = trial.play(data.take(batch), body, draws.take(batch), cue[batch], proposals.reshape(-1, 3))
        records.append(value.reshape(len(ix), 28, -1))
    scores = np.vstack(records)
    # Every gridded duplicate of the old action must give exactly the same outcome.
    row, k = np.nonzero((commands[:, None] == GRID).all(axis=2))
    np.testing.assert_array_equal(scores[row, 0], scores[row, k+1])
    return scores, commands


def advantage(scores, cue, first=True):
    reward = scores[:, :, 0]-.08*scores[:, :, 16]-.025*scores[:, :, 8]
    for t, charge in enumerate((1.25, 1.5, .75), start=1):
        reward -= charge*((scores[:, :1, 1] >= t) & (scores[:, :, 1] < t))
    if first:
        early = cue[:, :1] < scores[:, :, 21]*30.
        reward += early*(1.20*np.clip(scores[:, :, 18]/.09, 0., 1.)
                         +.60*np.clip(scores[:, :, 19]/.12, -1., 1.))
    return reward-reward[:, :1]


def target(values):
    g = values[:, 1:]
    contrasts = [g[:, col == 4.]-g[:, col == -4.] for col in GRID.T]
    return np.column_stack([x.mean(axis=1) for x in contrasts]).clip(-.4, .4)/.4


def fit(samples):
    x = np.vstack([v["x"] for v in samples])
    t = np.vstack([v["y"] for v in samples])
    flat = np.zeros((x.shape[1], 3))
    flat[0] = t.mean(axis=0)
    return dict(learned=motor.ridge(x, t), constant=flat,
                broken=motor.ridge(x, np.vstack([np.roll(v["y"], 101, axis=0) for v in samples])),
                later=motor.ridge(x, np.vstack([v["later"] for v in samples])))


def acquire():
    sensors = np.load(ROOT/"practice.npy", allow_pickle=False)
    samples, archive = [], {}
    for body in bank.BODIES:
        data = offers("practice", body)
        for j, gate in enumerate(GATES):
            cue = sensors[:, j]
            scores, commands = evaluate(cue, data, body)
            archive[body+"_"+gate] = scores
            archive[body+"_"+gate+"_original"] = commands
            used = cue[:, 0] < TICKS
            x = motor.features(cue[:, 1:], data.state, commands)
            samples.append(dict(x=x[used], y=target(advantage(scores, cue))[used],
                                later=target(advantage(scores, cue, False))[used]))
            print(body, gate, int(used.sum()), flush=True)
    archive.update(fit(samples))
    return archive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    start = process_time()
    archive = acquire()
    path = ROOT/"fit.npz"
    if args.record and not path.exists():
        with path.open("xb") as stream:
            np.savez_compressed(stream, **archive)
    with np.load(path, allow_pickle=False) as saved:
        for k, v in archive.items():
            np.testing.assert_array_equal(v, saved[k])
    print("Verified CPU s", round(process_time()-start, 3))


if __name__ == "__main__":
    main()
