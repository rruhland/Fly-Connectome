"""CL1739. Reissue the two acquired gain sets and matched controls."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import patch_speed as study
from .patch_speed import ROOT

NAMES = study.MODES + ("prior_reset", "prior_fixed")


def compare(rows, mode, other, metric):
    a = np.array([r["actors"][mode][metric] for r in rows])
    b = np.array([r["actors"][other][metric] for r in rows])
    d = a-b
    groups = [int(sum(x for x, r in zip(d, rows, strict=True) if r["group"] == g))
              for g in range(4)]
    return dict(total=int(a.sum()), gain=int(np.maximum(0, d).sum()), loss=int(np.maximum(0, -d).sum()),
                displaced=int(((a == 0) & (b > 0)).sum()),
                reached=[int((a >= j).sum()) for j in (1, 2, 3, 4, 8)], median=float(np.median(a)),
                first=[int(x) for x, r in zip(a, rows, strict=True) if not r["offer"]],
                delta=groups, omission=int(d.sum() - max(groups)))


def aggregate(rows, mode):
    grades = {k: compare(rows, mode, "prior", k) for k in
              ("hits", "high", "floor", "strong", "disk", "disk_floor")}
    actor = [r["actors"][mode] for r in rows]
    moves = [a["motion"] for a in actor if a["motion"] is not None]
    speed = {}
    for key in ("issued", "measured"):
        items = [m[key] for m in moves]
        speed[key] = {m: float(np.mean([v[m] for v in items if v[m] is not None]))
                      for m in ("speed", "jerk_per_speed")}
        speed[key]["rapid"] = sum(m["rapid"] for m in items)
    tails = [m["hold_deg"] for m in moves]
    return dict(**grades, motions=len(moves), changed=sum(a["changed"] for a in actor),
                **speed, worst=max(tails), tail=float(np.median(tails)))


def issue(play, job, p, e, x, bank, w):
    context = study.rates(x, study.stage(e["frames"]), w)
    variants = []
    for k, indices in (("carry", [0, 1, 2, 3, 4]), ("reset", [5, 7]), ("fixed", [6, 8])):
        m = bank[indices].copy()
        u, q = play(p, e, context[indices], m, learning=k)
        bank[indices] = m
        variants.append((indices, u, q))
    order = np.argsort(np.concatenate([a for a, _, _ in variants]))
    u, q = [np.concatenate([r[i] for r in variants])[order] for i in (1, 2)]
    job.motor.check_commands(e, u)
    if e["r"]["offer"] == 0:
        np.testing.assert_array_equal(u[[2, 0]], u[[5, 7]])
    return u, q


def replay(job, play, sim, history, g, arm, w):
    bank = job.run.start(len(w))
    for j, (e, p, x, _, _) in enumerate(history):
        assert (e["r"]["offer"], e["r"]["group"]) == (j, g)
        u, q = issue(play, job, p, e, x, bank, w)
        phase = [sim(job.timing.desynchronize(p, t), u, e["setup"]) for t in range(-6, 7)]
        if arm < 0:
            np.testing.assert_array_equal(u[0], e["tape"])
            h = phase[6][0]
            np.testing.assert_allclose(h[h[:, 3] > 0, :5], np.array(e["r"]["expected"]).reshape(-1, 5),
                                       rtol=0, atol=1e-7)
        n, high, disk = [np.stack([study.consecutive(h, e["deadline"], mm, test) for h in phase])
                         for mm, test in ((45, False), (50, False), (45, True))]
        assert np.all(disk <= n) and np.all(high <= n)
        actors = {}
        for i, key in enumerate(NAMES):
            b = phase[6][i]
            active = (b[:, 3] > 0) & (b[:, 3] < e["deadline"])
            movement = None
            if len(x):
                recon = job.run.audit.archive.measured(p, u[i])
                np.testing.assert_allclose(q[i], recon[:-1, 1:4], atol=1.e-8, rtol=0)
                movement = job.run.audit.motion(p, u[i], e["r"]["start"], e["stop"])
            actors[key] = dict(hits=int(n[6, i]), high=int(high[6, i]),
                               floor=int(n[:, i].min()), strong=int(high[:, i].min()),
                               disk=int(disk[6, i]), disk_floor=int(disk[:, i].min()),
                               changed=bool(np.any(u[i] != u[0])),
                               pitch=u[i, :, 1:4].astype(int).tolist(), contacts=b[active].tolist(),
                               phases=[a[:, i].tolist() for a in (n, high, disk)], motion=movement)
        yield dict(seed=e["r"]["seed"], offer=j, group=g, arm=arm, level=p[109],
                   actors=actors, stop=e["stop"], start=e["r"]["start"])


def screen():
    from . import local_timing as job
    model = ROOT / "fit.json"
    original = job.ROOT / "results.json.gz"
    training = json.loads(model.read_bytes())
    assert job.src.pins([Path(x) for x in training["pins"]]) == training["pins"]
    files = [model, original, Path(__file__), Path(study.__file__), Path(job.__file__)]
    ref = json.loads(gzip.decompress(original.read_bytes()))["data"]
    w = study.controls(*(np.array(training["fits"][k]["w"]) for k in ("point", "disk")))
    w = np.concatenate([w, w[[0, 0]]])
    panels = dict(original=[], switch=[], prior=[], adapt=[])
    with study.runtime(job) as (play, sim):
        for g, a, h in job.base.episodes(files, True):
            name = "original" if a < 0 else "switch"
            panels[name].extend(replay(job, play, sim, h, g, a, w))
        for k, g, a, h in job.current(files):
            panels[k].extend(replay(job, play, sim, h, g, a, w))
    summaries = {}
    for name, rows in panels.items():
        for r, old in zip(rows, ref[name], strict=True):
            assert (r["seed"], r["arm"]) == (old["seed"], old["arm"])
            prior = r["actors"]["prior"]
            for metric in ("pitch", "hits", "high", "floor", "strong"):
                assert prior[metric] == old[metric][0]
            assert prior["phases"][0] == [b[0] for b in old["times"]]
        summaries[name] = {k: aggregate(rows, k) for k in NAMES}
        print(name, {k: [summaries[name][k][m]["total"] for m in ("hits", "floor", "disk")]
                     for k in NAMES})
    result = dict(data=panels, stats=summaries, pins=job.src.pins(files), cpu=job.ref.job.cpu())
    with (ROOT / "results.json.gz").open("xb") as out:
        out.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    print(result["cpu"])


if __name__ == "__main__":
    screen()
