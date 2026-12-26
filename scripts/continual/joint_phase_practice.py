"""CL1636. Practice joint phase values using matched bodies and earlier releases."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import early_credit as practice, joint_phase as phase, relative_inverse_score as table
from .early_credit import run, train, law, fork, src, job

ROOT = Path("artifacts/cl1636_joint_phase")
LOCK = "88c36d4463c821a084847c0c952606e6abc73b148332d711ebaf1bf20301ca75"
TRAIN_SEED = 162900
PITCH = slice(1, 4)
cpu = run.audit.archive.cpu_time


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def write(path, value):
    def convert(x):
        if isinstance(x, (np.ndarray, np.generic)):
            return x.tolist()
        raise TypeError(type(x))
    with path.open("xb") as f:
        f.write(gzip.compress(json.dumps(value, default=convert, allow_nan=False,
                                         separators=(',', ':')).encode(), mtime=0))


def sources():
    protocol = ROOT / "PROTOCOL.md"
    assert sha256(protocol.read_bytes()).hexdigest() == LOCK
    return [protocol, Path(__file__), *run.sources(),
            *(Path(m.__file__) for m in (phase, practice, table, table.windows, table.motor,
                                         train, train.alt, job, job.study, job.trial))]


def phase_inputs(e, w):
    """Each row of the offline batch uses only the current frame of the tape."""
    x = np.repeat(e['x'][None], len(phase.OFFSETS), axis=0)
    for j, frame in enumerate(e['frames']):
        for k in (-1, 1):
            vector = phase.OFFSETS.index((k, k, k))
            row = phase.inputs(frame, e['origin'], e['x'][j], w, vector)
            for i in range(3):
                take = np.array([a[i] == k for a in phase.OFFSETS])
                first = 2 + 11 * i
                x[take, j, first:first + 2] = row[first:first + 2]
    return x


def table_receipts(p, requests):
    # Neutral start between separate reissues of table commands.
    arm = p.copy()
    arm[110:115] = 0.
    rows = []
    for name, _, tape in requests:
        q = run.audit.archive.measured(arm, tape)
        enc = np.floor(q[:, PITCH] / run.STEP + .5)
        du = np.diff(tape[:, PITCH], axis=0, prepend=np.zeros((1, 3)))
        rows.append((name, du, enc))
    return rows


def apply_table(rows):
    memory = phase.Response()
    for _, du, enc in rows:
        memory.learn(du, enc)
    return memory


def receipts(tape, q, start):
    # Camera activation is followed by a write. The final write lacks a next read.
    du = np.diff(tape[start - 1:-1, PITCH], axis=0)
    enc = np.floor(q[start:] / run.STEP + .5)
    return du, enc


def collect(play, sim, files):
    rng = np.random.default_rng(TRAIN_SEED)
    files.append(table.DONOR)
    games, missing = table.requests(table.DONOR)
    requests = [r for g in games for r in g]
    w = np.array(json.loads(run.BASE.read_bytes())['models']['free']['w'])
    rows = []
    for g, history in enumerate(train.histories(files, False)):
        rand = list(zip(rng.uniform(0, 1.5, (practice.VARIANTS - 3, 3)),
                        rng.choice([-1, 0, 1], practice.VARIANTS - 3)))
        prior = run.start(practice.VARIANTS)
        arms = practice.variants(history[0], rand)
        segments = requests[g * 4:g * 4 + 4]
        assert len(segments) == 4
        states = [apply_table(table_receipts(p, segments)) for p in arms]
        for e in history:
            lo = e['r']['start']
            assert lo is not None
            x = phase_inputs(e, w)
            visual = phase.optics(e['frames'][0])
            values, scores, features = [], [], []
            for j, p in enumerate(practice.variants(e, rand)):
                np.testing.assert_array_equal(p[31:107], arms[j][31:107])
                features.append(states[j].evidence())
                m = np.repeat(prior[j:j + 1], len(x), axis=0)
                u, q = play(p, e, x, m)
                job.check_commands(e, u)
                y = sim(p, u, e['setup'])
                value, hits, _ = train.measurements(e, q, u, y, p)
                prior[j] = m[0]
                states[j].learn(*receipts(u[0], q[0], lo))
                values.append(value)
                scores.append(hits)
            rows.append(dict(seed=e['r']['seed'], group=e['r']['group'], panel=e['panel'],
                             table=[s[0] for s in segments], visual=visual, evidence=features,
                             values=values, hits=scores))
        print("practice", len(rows), cpu(), flush=True)
    assert len(rows) == 56
    return rows, missing


def main(dest=ROOT / "fit.json.gz"):
    if dest.exists():
        raise FileExistsError(dest)
    files = sources()
    with run.runtime() as play, law.runtime(fork) as sim:
        rows, missing = collect(play, sim, files)
    models = {sign: phase.fit([r['visual'] for r in rows], [r['evidence'] for r in rows],
                              [r['values'] for r in rows], sign)
              for sign in ("all", "positive", "negative")}
    write(dest, dict(pins=src.pins(files), rows=rows, omitted=missing, models=models,
                     choices=phase.OFFSETS, cpu=cpu()))
    print("fit saved", cpu(), flush=True)


if __name__ == "__main__":
    main()
