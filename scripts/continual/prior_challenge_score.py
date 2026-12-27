"""CL1752. Reissue the delay control on two crossed camera histories."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import prior_challenge as study
from .prior_challenge import ROOT, ROLES, PAIRS, primary, parts


def summarize(rows):
    opened = [np.array(r["opening"]["mae"]) for r in rows if r["opening"] is not None]
    errors = np.stack([a.mean(1) for a in opened])
    first = np.stack([a[:, 0] for a in opened])
    grades = {k: np.stack([r[k] for r in rows]) for k in
              ("hits", "high", "floor", "strong", "turns", "issued", "tail")}
    stats, comparisons = {}, {}
    for j, role in enumerate(ROLES):
        y = grades["hits"][:, j]
        stats[role] = dict(first=first[:, j].mean(), early=errors[:, j].mean(),
                           reached=[(y >= k).sum() for k in (1, 2, 3, 4, 8)],
                           tail=grades["tail"][:, j].max(), median=np.median(y),
                           **{k: v[:, j].sum() for k, v in grades.items() if k != "tail"})
    for a, b in PAIRS:
        key = f"{ROLES[a]}-{ROLES[b]}"
        changed = [r["divergence"][key] for r in rows if r["divergence"][key] is not None]
        y, x = grades["hits"][:, a], grades["hits"][:, b]
        d = y-x
        assert not any(inc and r["divergence"][key] is None for r, inc in zip(rows, d, strict=True))
        delta = errors[:, b]-errors[:, a]
        comparisons[key] = dict(
            gained=d.clip(min=0).sum(), lost=(-d).clip(min=0).sum(),
            new=((x == 0) & (y > 0)).sum(), displaced=((x > 0) & (y == 0)).sum(),
            changed=len(changed), at_first=changed.count(0),
            differences=[(r["seed"], r["divergence"][key], inc)
                         for r, inc in zip(rows, d, strict=True) if inc],
            omitted=(d.sum()-d.max()), early_reduction=delta.mean()/errors[:, b].mean(),
            omitted_error=(delta.sum()-delta.max())/(len(errors)-1))
    return dict(scores=stats, comparisons=comparisons, eligible=len(opened), n=len(rows))


def audit_role(row, role, initial):
    idx = ROLES.index(role)
    estimate = initial[idx, :24].reshape(3, 8)[:, :3].sum(1)
    trace = [r["choice"]["body"] for r in row["trace"] if r["choice"]]
    if trace:
        np.testing.assert_allclose(trace[0], estimate, rtol=0, atol=1.e-12)
        if role == "frozen":
            np.testing.assert_array_equal(trace, np.broadcast_to(trace[0], (len(trace), 3)))
    return dict(length=len(trace), changed=sum(t != trace[0] for t in trace))


def previous(source, files, constants, weights, play, sim):
    anchor = primary.ROOT / "parts.json.gz"
    reference = json.loads(gzip.decompress(anchor.read_bytes()))
    files.extend([anchor, *map(Path, reference["pins"])])
    assert source.base.src.pins(list(map(Path, reference["pins"]))) == reference["pins"]
    for idx, (_, f, row, _) in enumerate(primary.streams(source.train, files)):
        if f["offer"] != 0:
            continue
        bank = study.states(source, row, constants)
        data = study.score(source, row, f, bank, weights, play, sim, "prior")
        old = reference["rows"][idx]
        assert f["seed"] == old["seed"]
        for role, n in (("table", 15), ("cold", 0), ("shape", 4)):
            j = ROLES.index(role)
            for k in ("pitch", "hits", "high", "floor", "strong", "turns", "issued"):
                np.testing.assert_array_equal(data[k][j], old[k][n])
        yield data


def generate():
    from . import table_observer as source, readiness_margin as archive

    protocol = ROOT / "PROTOCOL.md"
    assert sha256(protocol.read_bytes()).hexdigest() == study.LOCK
    files = [protocol, Path(__file__), Path(study.__file__), Path(source.__file__), source.JS,
             source.ROOT / "PROTOCOL.md", archive.JS, archive.sim.FIT, archive.sim.base.SCRIPT,
             *(Path(m.__file__) for m in (archive, archive.sim, archive.sim.reach, archive.sim.base)),
             *(source.JS.with_name(k + ".cjs") for k in (
                 "stopping_play", "position_response", "plant_switch", "recall_plant",
                 "shared_opening", "motor_recourse", "rate_feedback", "lag_probe"))]
    constants, mechanics = source.learned(), archive.sim.constants()
    weights = np.array(json.loads(source.run.BASE.read_bytes())["models"]["free"]["w"])
    blocks, holds = [], []
    with source.train.fit.runtime() as (play, sim):
        for i in range(16):
            data = study.block(source, archive, i, files, constants, mechanics, weights, play, sim)
            data["audit"] = {m: audit_role(study.load(source, i, m, []), m, data["initial"])
                             for m in source.MODES}
            blocks.append(data)
            print(i, data["cold"]["hits"], data["table"]["hits"], flush=True)
        old = list(previous(source, files, constants, weights, play, sim))
    assert len(old) == 20
    for i in range(16, 20):
        row = study.load(source, i, "table", files)
        assert row["level"] is None and not any(x["started"] for x in row["trace"])
        holds.append(dict(seed=row["seed"], initial=study.states(source, row, constants)[:, :24],
                          active=False))
    stats = {name: summarize([b[name] for b in blocks]) for name in ("cold", "table")}
    stats["old"] = summarize(old)
    data = dict(roles=ROLES, blocks=blocks, holds=holds, old=old, stats=stats,
                pins=source.base.src.pins(files))
    payload = json.dumps(data, default=lambda x: x.tolist(), allow_nan=False,
                         separators=(",", ":")).encode()
    with (ROOT / "results.json.gz").open("xb") as f:
        f.write(gzip.compress(payload, mtime=0))
    for name, panel in stats.items():
        print(name, panel["eligible"], [(key, round(x["early"], 3), x["hits"])
                                       for key, x in panel["scores"].items()])


if __name__ == "__main__":
    generate()
