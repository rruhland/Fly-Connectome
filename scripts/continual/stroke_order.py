"""CL1740. Challenge the chronology of table reissues at matched excitation."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path("artifacts/cl1740_stroke_order")
PROTOCOL = "c483a102800016ea14dfd28b3271f3b4124100b6671628af1b8db7fa9f8ddfe7"
SOURCE = Path("artifacts/cl1702_transfer_impulses/results.json.gz")
SOURCE_HASH = "a0f1e39b49bb1eb5b87a2f2d452a05c452ca6d8a8aef07277ca9f3bcefebc839"
ROLES = ("prior", "full", "forward", "reverse", "wrong_f", "wrong_r",
         "reset_f", "reset_r", "frozen_f", "frozen_r")
PAIRS = [(2, 3), (2, 0), (3, 0), (2, 4), (3, 5), (2, 6), (3, 7), (2, 8), (3, 9)]
ACTIVE = 16
HOLD = 15


def paired(tape):
    """Reverse the ordered signed increments while keeping both starts neutral."""
    tape = np.asarray(tape, dtype=float)
    if tape.shape != (ACTIVE + HOLD, 5) or not np.array_equal(tape, np.rint(tape)):
        raise ValueError("Expected a 31 by 5 tape of whole counts")
    if not np.all(tape[ACTIVE:] == tape[ACTIVE - 1]):
        raise ValueError("Expected 15 final holds")
    half = np.rint(np.diff(tape[:ACTIVE], axis=0, prepend=np.zeros((1, 5))) / 2.)
    paths = []
    for increments in (half, half[::-1]):
        du = np.pad(increments, ((0, HOLD), (0, 0)))
        u = du.cumsum(axis=0)
        if (abs(u).max() > 34 or abs(du).max() > 8 or
                abs(np.diff(du, axis=0, prepend=np.zeros((1, 5)))).max() > 4):
            raise ValueError("Motion exceeds envelope")
        paths.append(u)
    return paths


def calibration(base, game, p, wrong):
    requests = [[], []]
    for name, pid, tape in game:
        for batch, motion in zip(requests, paired(tape), strict=True):
            batch.append((name, pid, motion))
    receipts = base.table.study.table_receipts
    bank = base.run.start(len(ROLES))
    bank[1] = base.learn(bank[0], receipts(p, game))
    panels = [receipts(p, g) for g in requests]
    for pair in zip(*panels, strict=True):
        grams = []
        for _, du, enc in pair:
            x, _ = base.regressor(du, enc)
            a = x.reshape(-1, 24)
            grams.append(a.T @ a)
        np.testing.assert_array_equal(*grams)
    for j, records in enumerate(panels):
        bank[2+j] = base.learn(bank[0], records)
        bank[4+j] = base.learn(bank[0], receipts(wrong, requests[j]))
    np.testing.assert_array_equal(bank[2, 24:], bank[3, 24:])
    bank[6:8] = bank[8:] = bank[2:4]
    return bank, panels


def block(base, history, old, games, play, sim):
    group, arm = old["group"], old["arm"]
    table = base.table
    first = table.condition(history[0], arm, None)
    wrong = table.condition(history[0], table.OTHER[arm], None)
    start, panels = calibration(base, games[2*group], first, wrong)
    probe = table.study.table_receipts(first, games[2*group+1])
    bank = start.copy()
    before = base.predict(bank, probe)
    rows = []
    for e, check in zip(history, old["rows"], strict=True):
        r = e["r"]
        assert (group, r["offer"], r["seed"]) == (r["group"], len(rows), check["seed"])
        p = table.condition(e, arm, None)
        np.testing.assert_array_equal(p[31:107], first[31:107])
        x = np.repeat(base.fit.baseline(e)[None], len(bank), axis=0)
        bank[6:8] = start[6:8]
        u1, q1 = play(p, e, x[:8], bank[:8])
        u2, q2 = play(p, e, x[8:], start[8:].copy(), learning="snapshot")
        u, q = np.vstack([u1, u2]), np.vstack([q1, q2])
        if not rows:
            np.testing.assert_array_equal(u[2:4], u[6:8])
        base.fit.motor.check_commands(e, u)
        _, turns, issued, tail = base.motion.motion(e, q, u)
        y = sim(p, u, e["setup"])
        grade = base.run.fit.prev.count
        hits = grade(y, e["deadline"])
        shifted = [grade(sim(base.fit.timing.desynchronize(p, t), u, e["setup"]),
                         e["deadline"]) for t in (-6, 6)]
        row = dict(offer=r["offer"], seed=r["seed"], hits=hits, high=grade(y, e["deadline"], 50),
                   floor=np.minimum.reduce([hits, *shifted]), turns=turns, issued=issued, tail=tail,
                   pitch=u[:, :, 1:4].astype(int), start=r["start"], stop=e["stop"],
                   tail_intervals=min(15, q.shape[1] - 1 - e["stop"]))
        for key in ("pitch", "hits", "high", "floor", "turns", "issued", "tail"):
            np.testing.assert_array_equal(row[key][:2], check[key][:2])
        for a, b in PAIRS:
            changes = np.flatnonzero(np.any(u[a] != u[b], axis=1))
            if changes.size:
                t = changes[0]
                assert r["start"] <= t < e["stop"]
                np.testing.assert_array_equal(q[a, :t+1], q[b, :t+1])
            else:
                assert hits[a] == hits[b]
        rows.append(row)
    after = base.predict(bank, probe)
    assert before[-2:] == after[-2:]
    for stage, data in (("before", before), ("after", after)):
        np.testing.assert_allclose(data[:2], old[stage][:2], atol=1e-12, rtol=0)
    return dict(group=group, arm=arm, before=before, after=after, rows=rows,
                initial=start[:, :24], final=bank[:, :24], receipts=panels, probes=probe)


def summarize(blocks):
    """Aggregate across setup by arm blocks. Never update on held-out probes."""
    scores = {}
    rows = [r for b in blocks for r in b["rows"]]
    fields = {key: np.array([r[key] for r in rows])
              for key in ("hits", "high", "floor", "turns", "issued", "tail")}
    first = np.array([r["offer"] == 0 for r in rows])
    before = np.array([b["before"] for b in blocks])
    after = np.array([b["after"] for b in blocks])
    for j, role in enumerate(ROLES):
        y = fields["hits"][:, j]
        movement = after[:, j] - before[:, j]
        scores[role] = dict(before=before[:, j].mean(0), after=after[:, j].mean(0),
                            better=(movement < -1e-9).sum(0), worse=(movement > 1e-9).sum(0),
                            first=y[first].sum(), later=y[~first].sum(), hits=y.sum(),
                            reached=[(y >= k).sum() for k in (1, 2, 3, 4, 8)],
                            tail=fields["tail"][:, j].max(),
                            **{k: fields[k][:, j].sum() for k in ("turns", "issued", "high", "floor")})
    return scores


def contrasts(blocks):
    rows = [r for b in blocks for r in b["rows"]]
    hits = np.array([r["hits"] for r in rows])
    results = {}
    for a, b in PAIRS:
        d = hits[:, a] - hits[:, b]
        diffs = []
        for r in rows:
            changes = np.flatnonzero((np.array(r["pitch"][a]) != r["pitch"][b]).any(axis=1))
            if changes.size:
                diffs.append((r["seed"], changes[0] - r["start"]))
        results[f"{ROLES[a]}-{ROLES[b]}"] = dict(
            gained=d.clip(min=0).sum(), lost=(-d).clip(min=0).sum(),
            openings_lost=((hits[:, a] == 0) & (hits[:, b] > 0)).sum(),
            openings_won=((hits[:, a] > 0) & (hits[:, b] == 0)).sum(),
            changed=len(diffs), first_changed=sum(offset == 0 for _, offset in diffs),
            different_grades=[(r["seed"], blocks[i//6]["arm"], d[i])
                              for i, r in enumerate(rows) if d[i]])
    return results


def report(blocks):
    omitted = {}
    for axis in ("group", "arm"):
        for key in sorted({b[axis] for b in blocks}):
            omitted[f"{axis}-{key}"] = summarize([b for b in blocks if b[axis] != key])
    return dict(scores=summarize(blocks), contrasts=contrasts(blocks), omitted=omitted,
                setups=[summarize([b for b in blocks if b["group"] == i]) for i in range(4)])


def main():
    from . import transfer_impulses as base

    protocol = ROOT / "PROTOCOL.md"
    assert sha256(protocol.read_bytes()).hexdigest() == PROTOCOL
    assert sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_HASH
    old = json.loads(gzip.decompress(SOURCE.read_bytes()))
    files = list(map(Path, old["pins"]))
    assert base.src.pins(files) == old["pins"]
    files += [SOURCE, protocol, Path(__file__)]
    games, missing = base.table.table.requests(base.table.table.TEST)
    assert [len(g) for g in games] == [3, 3, 5, 1, 2, 2, 7, 3] and missing == old["missing"]
    data = []
    with base.fit.runtime() as (play, sim):
        for hist in base.films.histories(files):
            for arm in base.table.NOVEL:
                prev = old["histories"][len(data)]
                assert prev["arm"] == arm
                data.append(block(base, hist, prev, games, play, sim))
    assert len(data) == 32
    out = dict(pins=base.src.pins(files), roles=ROLES, missing=missing, blocks=data,
               **report(data))
    payload = json.dumps(out, default=lambda a: a.tolist(), allow_nan=False,
                         separators=(",", ":")).encode()
    with (ROOT / "results.json.gz").open("xb") as f:
        f.write(gzip.compress(payload, mtime=0))
    for key, row in out["scores"].items():
        print(key, row["before"], row["after"], row["first"], row["hits"])


if __name__ == "__main__":
    main()
