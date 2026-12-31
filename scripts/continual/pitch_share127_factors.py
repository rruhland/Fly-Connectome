"""Offline ablations of the physical distribution. No fitting or control."""
from pathlib import Path
from time import process_time

import numpy as np

from . import pitch_share127_phase as phase
from .pitch_share127_phase import fit, ROOT, panel, screen, learned

BLOCKS = dict(tilt=[108, 121, 122, 123], release=list(range(115, 121)),
              surface=[109, *range(128, 139), *range(141, 144)])


def slope(params, theta):
    p = params.copy()
    previous = p[..., 108]
    x, y, z = p[..., 121:124].transpose(2, 0, 1)
    d = theta-previous
    h = np.hypot(x, z)
    along = np.stack((-y*x/h, h, -y*z/h), axis=-1)
    p[..., 121:124] = np.cos(d)[..., None]*p[..., 121:124]+np.sin(d)[..., None]*along
    p[..., 108] = theta
    return p


def main():
    t = process_time()
    hist = np.stack([panel.room("desk", i)[0] for i in range(8)])
    w = [learned()["frozen"], learned()["prior"]]
    results = {}
    for i in range(8):
        d = screen.train.batch(2128100+i, 8, 8, True)
        short = d.p.copy()
        threshold = d.lens[..., 5]-short[..., 117, None]
        d.config[:, :3] = [1., .007602, -1.]
        d.config[:, 3:] = fit.rig.body.bodies()["coupled"]
        cases = {"history": hist, "short": short}
        for name, a, b in (("history", hist, short), ("short", short, hist)):
            for k, indexes in BLOCKS.items():
                p = a.copy()
                p[..., indexes] = b[..., indexes]
                cases[name+"_"+k] = p
        np.testing.assert_allclose(slope(hist, short[..., 108]), cases["history_tilt"], atol=1.e-12)
        rng = np.random.default_rng([i, 127, 81])
        theta = rng.uniform(.0, 7., (8, 1))
        for name, sign in (("positive", 1.), ("negative", -1.)):
            cases[name] = slope(hist, np.deg2rad(sign*theta))
        for k, p in cases.items():
            d.p[:] = p
            d.lens[..., 5] = threshold+p[..., 117, None]
            result = fit.run(d, w, "frozen")
            results.setdefault(k, []).append(result)
    rows = {k: np.concatenate(v, axis=1) for k, v in results.items()}
    with np.load(phase.OUT, allow_pickle=False) as f:
        np.testing.assert_array_equal(rows["history"], f["usual"][:2])
    summary = {k: screen.describe(v, ("frozen", "prior")) for k, v in rows.items()}
    for k, v in summary.items():
        print(k, *[a["all"]["reached"] for a in v.values()], flush=True)
    data = ROOT/"factors.npz"
    with data.open("xb") as f:
        np.savez_compressed(f, **rows)
    sources = {data, Path(__file__), phase.OUT, Path(phase.__file__), ROOT/"FACTORS.md"}
    fit.src.write(ROOT/"factors.json", dict(data=summary, files=fit.src.pin(sources), cpu=process_time()-t))


if __name__ == "__main__":
    main()
